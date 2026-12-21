"""Validate calibrated branching, conditional estimates and the CLI reports."""

from dataclasses import asdict
from pathlib import Path
import csv
import json
import unittest

import numpy as np

from pyscf_esd import AntennaKinetics, Transition, estimate_feeding_yield, fit_antenna_branching
from pyscf_esd.antenna_cli import replay_antenna, replay_antenna_data
from tempfile import TemporaryDirectory


class BranchingFitTests(unittest.TestCase):
    def setUp(self):
        self.initial = {"D": 1.}
        self.states = ("D", "U", "L", "T")
        self.fixed = (Transition("L", "T", 1.5e8, "IC"), Transition("T", None, 4.e7, "radiative"))
        self.network = AntennaKinetics(self.states, (
            Transition("D", "U", 1.3e9, "transfer"),
            Transition("U", "L", 6.0e8, "IC"),
            Transition("U", None, 2.0e8, "dark"),
            Transition("U", "T", 2.0e8, "bypass"),
            *self.fixed,
        ))
        # Create the signals from an independently specified true rate network.
        truth = AntennaKinetics(self.states, (
            Transition("D", "L", 1.3e9 * .35, "transfer"),
            Transition("D", "U", 1.3e9 * .65, "transfer"),
            Transition("U", "L", 5.e8, "IC"), Transition("U", None, 3.e8, "dark"),
            Transition("U", "T", 2.e8, "bypass"), *self.fixed,
        ))
        t = np.linspace(0., 30.e-9, 61)
        pop = truth.populations(t, self.initial)
        self.lower = {"times_s": t.tolist(), "signal": (pop[:, 2] + .24 * pop[:, 1]).tolist(),
                      "probe": {"L": 1., "U": .24}, "probe_origin": "calibrated", "gain": 1.,
                      "fit_window_s": [0., 8.e-9], "checks_s": {"withheld": [8.e-9, 31.e-9]}}
        self.upper = self.lower | {"signal": pop[:, 1].tolist(), "probe": "U"}
        self.feeding = {"kind": "IC", "loss_kind": "dark", "yield_bounds": [.4, .6],
                        "selective_excitation": {"intermediate_signal": .015, "destination_signal": .03}}
        self.options = {"source": "D", "targets": ["L", "U"], "kind": "transfer",
                        "fraction_points": 21, "yield_points": 11, "resolution": .001,
                        "traces": {"Lower": self.lower, "Upper": self.upper}, "feeding": self.feeding}

    def test_selective_emission_yield(self):
        self.assertAlmostEqual(estimate_feeding_yield(.015, .03), .50)
        self.assertEqual(estimate_feeding_yield(0., .03), 0.)
        for pair in ((.031, .03), (-.1, 1.), (1., 0.)):
            with self.assertRaises(ValueError):
                estimate_feeding_yield(*pair)

    def test_joint_calibrated_fit_recovers_fraction_yield_and_decay(self):
        fit = fit_antenna_branching(self.network, self.initial, **self.options)
        self.assertEqual(fit["status"], "resolved_with_calibration")
        self.assertAlmostEqual(fit["fraction"], .35)
        self.assertAlmostEqual(fit["feeding"]["scenario_yield"], .5)
        self.assertAlmostEqual(fit["feeding"]["maximum_feeding_yield"], .8)
        self.assertAlmostEqual(fit["feeding"]["scenario_exit_lifetime_s"] / 1.e-9, 1.)
        self.assertAlmostEqual(fit["feeding"]["scenario_rate_s_inverse"], 5.e8)
        self.assertAlmostEqual(sum(fit["scenario_partial_rates_s_inverse"].values()), 1.3e9)
        np.testing.assert_allclose(fit["traces"]["Lower"]["predictions"]["fit"],
                                   sum(np.asarray(x) for x in fit["traces"]["Lower"]["contributions"].values()))
        self.assertLess(fit["traces"]["Lower"]["scores"]["fit"]["withheld"]["nrmse"], 1.e-12)
        self.assertEqual(len(fit["profile"]["nrmse_surface"]), 11)

    def test_unknown_optical_calibration_preserves_only_conditional_weight(self):
        lower = self.lower | {"probe_origin": "assumed"}
        fit = fit_antenna_branching(self.network, self.initial,
                                   **(self.options | {"traces": {"Lower": lower}}))
        self.assertIsNone(fit["fraction"])
        self.assertAlmostEqual(fit["conditional_fraction"], .35)
        self.assertEqual(fit["status"], "indeterminate")

    def test_no_calibration_for_free_yield_and_free_gain(self):
        lower = {k: v for k, v in self.lower.items() if k != "gain"}
        lower.update(gain_window_s=[8.e-9, 31.e-9], checks_s={})
        fit = fit_antenna_branching(self.network, self.initial, **(self.options | {
            "traces": {"Lower": lower}, "feeding": {"kind": "IC", "loss_kind": "dark"},
        }))
        self.assertIsNone(fit["fraction"])
        self.assertIn("lack independent calibration", " ".join(fit["reasons"]))

    def test_free_gain_with_bounded_yield_can_hide_a_continuous_ridge(self):
        # Even independently measured yield bounds are not a point calibration.
        # With selective lower-state detection, these two branches have the
        # same shape after gain fitting at any fixed effective mixing weight.
        network = AntennaKinetics(("D", "U", "L"), (
            Transition("D", "U", 1.e9, "transfer"),
            Transition("U", "L", 4.e8, "IC"),
            Transition("L", None, 1.e7, "loss"),
        ))
        truth = AntennaKinetics(network.states, (
            Transition("D", "L", .35e9, "transfer"),
            Transition("D", "U", .65e9, "transfer"),
            Transition("U", "L", .2e9, "IC"),
            Transition("U", None, .2e9, "dark"),
            Transition("L", None, 1.e7, "loss"),
        ))
        times = np.linspace(0., 80.e-9, 81)
        signal = truth.populations(times, self.initial)[:, 2]
        fit = fit_antenna_branching(network, self.initial, **(self.options | {
            "feeding": {"kind": "IC", "loss_kind": "dark", "yield_bounds": [.4, .6]},
            "traces": {"Lower": {"times_s": times, "signal": signal, "probe": "L",
                                 "probe_origin": "calibrated", "fit_window_s": [0., 20.e-9],
                                 "gain_window_s": [20.e-9, 81.e-9]}},
        }))
        self.assertAlmostEqual(fit["conditional_fraction"], .35)
        self.assertIsNone(fit["fraction"])
        self.assertIn("independently", " ".join(fit["reasons"]))

    def test_selective_calibration_of_recycled_intermediate_is_rejected(self):
        # An exit through T can still reach L. The measured same-band ratio
        # includes those arrivals, while the fitted per-exit yield does not.
        network = AntennaKinetics(self.states, self.network.transitions + (
            Transition("T", "L", 3.e7, "return"),
        ))
        with self.assertRaisesRegex(ValueError, "eventual feeding"):
            fit_antenna_branching(network, self.initial, **self.options)

    def test_unsupported_yield_bounds_and_reused_samples_rejected(self):
        with self.assertRaisesRegex(ValueError, "adjustable exit"):
            fit_antenna_branching(self.network, self.initial, **(self.options | {
                "feeding": self.feeding | {"yield_bounds": [.4, .9]},
            }))
        with self.assertRaisesRegex(ValueError, "reuse"):
            fit_antenna_branching(self.network, self.initial, **(self.options | {
                "traces": {"Lower": self.lower | {"checks_s": {"bad overlap": [0., 4.e-9]}}},
            }))

    def test_network_with_return_to_donor(self):
        # Recycling makes the endpoint interpolation invalid at intermediate shares.
        events = self.network.transitions + (Transition("L", "D", 1.1e8, "return"),)
        net = AntennaKinetics(self.states, events)
        truth = AntennaKinetics(self.states, tuple(e for e in events if e.source != "D") + (
            Transition("D", "L", .35 * 1.3e9, "transfer"),
            Transition("D", "U", .65 * 1.3e9, "transfer"),
        ))
        samples = self.upper["times_s"]
        upper = self.upper | {"signal": truth.populations(samples, self.initial)[:, 1].tolist()}
        fit = fit_antenna_branching(net, self.initial,
                                   **(self.options | {"traces": {"Upper": upper}, "feeding": None}))
        self.assertAlmostEqual(fit["fraction"], .35)
        self.assertLess(fit["profile"]["minimum"], 1.e-12)

    def test_cli_generates_report_tables_and_plots(self):
        try:
            import matplotlib
        except ModuleNotFoundError:
            self.skipTest("plot extra unavailable")
        model = {"schema_version": 1, "states": list(self.states), "initial": self.initial,
                 "times_s": self.lower["times_s"], "rates": [asdict(e) for e in self.network.transitions],
                 "branching": self.options}
        self.assertAlmostEqual(replay_antenna_data(model)["branching"]["fraction"], .35)
        with TemporaryDirectory() as path:
            root = Path(path)
            config = root / "model.json"
            config.write_text(json.dumps(model), encoding="utf-8")
            report_dir = root / "report"
            self.assertEqual(replay_antenna([str(config), "--output", str(report_dir),
                                           "--plots", "--verbosity", "0"]), 0)
            html = (report_dir / "report.html").read_text(encoding="utf-8")
            txt = (report_dir / "report.txt").read_text(encoding="utf-8")
            for name in ("branching-traces", "branching-profile"):
                self.assertIn(name + ".png", html)
                self.assertTrue((report_dir / (name + ".svg")).is_file())
            self.assertIn("35.0% direct transfer", txt)
            with (report_dir / "branching-traces.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            original = [float(x["signal"]) for x in rows if x["channel"] == "Lower" and x["series"] == "measured"]
            np.testing.assert_array_equal(original, self.lower["signal"])


if __name__ == "__main__":
    unittest.main()
