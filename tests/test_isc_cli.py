"""Verify prepared-rate replay through the same entry point as the installed command."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from math import pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pyscf_esd.cli import main
from pyscf_esd.isc import ISCChannel, load_isc_channel, save_isc_channel


class ISCReplayCLITests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "results"

    def archive(self, final_state="T1", strength=1e-5, freq=0.005, shift=0.0):
        channel = ISCChannel([freq], [freq], electronic_gap_hartree=0.0,
                             soc_hartree=[strength, 0.0, 0.0], shift_au=[shift], final_state=final_state)
        path = self.directory / f"{final_state}.npz"
        save_isc_channel(path, channel)
        return str(path)

    def run_cli(self, *args):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            return main(["isc", *args, "--width", "200", "--output", str(self.output)])

    def test_two_distinct_triplets_are_summed_and_published(self):
        first, second = self.archive("T1"), self.archive("T2", strength=2e-5j)
        with patch("pyscf_esd.cli.run_vibronic", side_effect=AssertionError("electronic workflow in ISC replay")):
            self.assertEqual(self.run_cli(first, second, "--temperature", "77"), 0)
        data = json.loads((self.output / "rates.json").read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "complete")
        self.assertEqual([c["final_state"] for c in data["channels"]], ["T1", "T2"])
        prefactor = 2 * pi / 2.4188843265864e-17
        peak_per_hartree = 219474.6313632 / (sqrt(2 * pi) * 200)
        self.assertAlmostEqual(data["total_rate_s_inverse"] / (5e-10 * prefactor * peak_per_hartree), 1, places=6)
        report = (self.output / "report.txt").read_text(encoding="utf-8")
        for text in ("77 K", "S1 -> T2", "Interference", "0-0 gap", "Total kISC", "s^-1"):
            self.assertIn(text, report)

    def test_duplicate_or_incompatible_channels_do_not_publish_a_total(self):
        first, mismatched = self.archive("T1"), self.archive("T2", freq=0.006)
        for other in (first, mismatched):
            with self.subTest(other=other):
                self.assertEqual(self.run_cli(first, other), 2)
                self.assertFalse(self.output.exists())

    def test_report_preserves_signed_minimum_gap_and_zpe_once(self):
        cm = 219474.6313632
        path = self.directory / "unequal.npz"
        channel = ISCChannel([1000 / cm], [1100 / cm], electronic_gap_hartree=-150 / cm,
                             soc_hartree=[1e-5, 0.0, 0.0])
        save_isc_channel(path, channel)
        self.assertEqual(self.run_cli(str(path)), 0)
        report = (self.output / "report.txt").read_text(encoding="utf-8")
        for label, expected in (("Electronic minimum gap", -150), ("Zero-point correction", 50), ("0-0 gap", -100)):
            line, = (line for line in report.splitlines() if line.startswith(label))
            self.assertIn("(final - initial)", line)
            self.assertAlmostEqual(float(line.split()[-2]), expected, places=4)

    def test_excited_initial_level_and_incomplete_replay(self):
        first = self.archive()
        self.assertEqual(self.run_cli(first, "--method", "explicit", "--level", "1", "--final-max-quanta", "0"), 2)
        data = json.loads((self.output / "rates.json").read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "incomplete")
        self.assertIn("Unconverged estimate", (self.output / "report.txt").read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit):
            self.run_cli(first)
        self.assertEqual(data, json.loads((self.output / "rates.json").read_text(encoding="utf-8")))

    def test_archive_roundtrip_preserves_complex_slopes_and_rejects_silent_downgrades(self):
        path = self.directory / "complex.npz"
        slopes = np.array([[2j, 1 - 3j, 0.0]]) * 1e-6
        channel = ISCChannel([0.004], [0.005], electronic_gap_hartree=-0.01,
                             soc_hartree=[0.0, 1j, 1.0], soc_derivatives=slopes, shift_au=[3.0],
                             spin_basis=("-1", "0", "+1"), expansion_origin="final")
        save_isc_channel(path, channel)
        restored = load_isc_channel(path)
        np.testing.assert_array_equal(restored.soc_derivatives, slopes)
        np.testing.assert_array_equal(restored.soc_hartree, channel.soc_hartree)
        self.assertEqual(restored.spin_basis, channel.spin_basis)
        self.assertEqual(restored.expansion_origin, "final")
        with np.load(path, allow_pickle=False) as archive:
            values = dict(archive)
        for missing in ("soc_derivatives", "rotation", "shift_au"):
            with self.subTest(missing=missing):
                np.savez(path, **{key: val for key, val in values.items() if key != missing})
                with self.assertRaisesRegex(ValueError, "archive fields"):
                    load_isc_channel(path)

    def test_partial_archive_write_leaves_original_readable(self):
        path = Path(self.archive())
        original = path.read_bytes()
        channel = load_isc_channel(path)

        def fail(stream, **data):
            stream.write(b"partial")
            raise OSError("simulated storage failure")

        with patch("numpy.savez_compressed", side_effect=fail), self.assertRaises(OSError):
            save_isc_channel(path, channel)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_total_rejects_weighted_or_incomplete_triplet(self):
        for labels, weights in ((("x",), None), (("x", "y", "z"), [1/3] * 3)):
            path = self.directory / "partial.npz"
            channel = ISCChannel([0.005], [0.005], electronic_gap_hartree=0.0, spin_basis=labels,
                                 spin_weights=weights, soc_hartree=[1e-5] * len(labels))
            save_isc_channel(path, channel)
            self.assertEqual(self.run_cli(str(path)), 2)
            self.assertFalse(self.output.exists())

    def reverse_archive(self, final, weights, *, initial="T1", basis=("x", "y", "z"), suffix=""):
        path = self.directory / f"reverse-{final}{suffix}.npz"
        channel = ISCChannel([0.005], [0.005], electronic_gap_hartree=0., soc_hartree=[1e-5, 2e-5j, 4e-5],
                             initial_state=initial, final_state=final, spin_basis=basis,
                             spin_weights=weights, spin_preparation="initial_triplet")
        save_isc_channel(path, channel)
        return str(path)

    def test_reverse_triplet_populations_are_used_for_a_weighted_total(self):
        weights = [0.2, 0.3, 0.5]
        first, second = (self.reverse_archive(final, weights) for final in ("S0", "S1"))
        self.assertEqual(self.run_cli(first, second), 0)
        data = json.loads((self.output / "rates.json").read_text(encoding="utf-8"))
        self.assertEqual(data["spin_preparation"], "initial_triplet")
        expected = 2 * (np.array([1, 4, 16]) @ weights) * 1e-10 * 2 * pi / 2.4188843265864e-17
        expected *= 219474.6313632 / (sqrt(2 * pi) * 200)
        self.assertAlmostEqual(data["total_rate_s_inverse"] / expected, 1, places=6)
        for item in data["channels"]:
            self.assertEqual(item["result"]["spin_weights"], weights)
        report = (self.output / "report.txt").read_text(encoding="utf-8")
        for description in ("Triplet-to-singlet", "Initial triplet population average", "x=0.2, y=0.3, z=0.5"):
            self.assertIn(description, report)

    def test_reverse_total_rejects_mixed_or_incompatible_preparations(self):
        first = self.reverse_archive("S0", [0.2, 0.3, 0.5])
        same_final = self.reverse_archive("s00", [0.2, 0.3, 0.5])
        wrong_weights = self.reverse_archive("S1", [0.3, 0.2, 0.5], suffix="-weights")
        wrong_basis = self.reverse_archive("S1", [0.2, 0.3, 0.5], basis=("y", "x", "z"), suffix="-basis")
        wrong_state = self.reverse_archive("S1", [0.2, 0.3, 0.5], initial="T2", suffix="-state")
        for other in (first, same_final, wrong_weights, wrong_basis, wrong_state, self.archive()):
            with self.subTest(other=other):
                self.assertEqual(self.run_cli(first, other), 2)
                self.assertFalse(self.output.exists())

    def test_explicit_spin_preparation_validates_individual_canonical_labels(self):
        for initial, final, role in (("S1", "ground", "initial"), ("Emitter", "T1", "final"), ("T0", "S0", "initial")):
            with self.subTest(initial=initial, final=final), self.assertRaisesRegex(ValueError, f"canonical {role}"):
                self.reverse_archive(final, [0.2, 0.3, 0.5], initial=initial)

        path = Path(self.reverse_archive("S2", [0.2, 0.3, 0.5]))
        self.assertEqual(load_isc_channel(path).final_state, "S2")
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        metadata = json.loads(arrays["metadata"].item())
        metadata["final_state"] = "T2"
        arrays["metadata"] = np.array(json.dumps(metadata))
        np.savez(path, **arrays)
        self.assertEqual(self.run_cli(str(path)), 2)
        self.assertFalse(self.output.exists())

    def test_legacy_reverse_archive_replay(self):
        path = self.directory / "legacy-reverse.npz"
        channel = ISCChannel([0.005], [0.005], electronic_gap_hartree=0., soc_hartree=[1e-5, 2e-5j, 4e-5],
                             initial_state="T1", final_state="S0", spin_weights=[0.2, 0.3, 0.5])
        save_isc_channel(path, channel)
        self.assertIsNone(load_isc_channel(path).spin_preparation)
        self.assertEqual(self.run_cli(str(path)), 0)
