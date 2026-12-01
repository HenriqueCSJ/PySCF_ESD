"""Portable, independent recovery of the prepared harmonic model."""

from dataclasses import replace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pyscf_esd import (
    WorkflowIncomplete, harmonic_spectrum, load_harmonic_model, run_harmonic_archive,
    run_prepared_ah, run_vibronic, save_harmonic_model,
)
from pyscf_esd.cli import main
from pyscf_esd.cpu import ScfAttempt, UnstableReferenceError
from pyscf_esd.cpu_workflow import CpuVibronicResult
from pyscf_esd.electronic_workflow import ElectronicPreparation
from pyscf_esd.harmonic import _KB_HARTREE_PER_K
from pyscf_esd.pyscf_adapter import AdiabaticHessianParameters, VerticalGradientParameters
from pyscf_esd.spectral_properties import HARTREE_TO_WAVENUMBER, _EINSTEIN_A_FACTOR, _HARTREE_TO_JOULE


def _model():
    angle = .28
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    modes = np.eye(9)[:2].reshape(2, 3, 3) / 60
    return AdiabaticHessianParameters(
        ground_frequencies_hartree=np.array([.005, .007]), excited_frequencies_hartree=np.array([.0055, .0075]),
        gap_00_hartree=.12, rotation=rotation, shift_au=np.array([10., -7.]),
        ground_cartesian_mode_derivatives_au=modes,
        excited_cartesian_mode_derivatives_au=(rotation @ modes.reshape(2, -1)).reshape(modes.shape),
        excited_alignment_rotation=np.eye(3), excited_alignment_translation_bohr=np.array([0., .1, .2]),
        subspace_singular_values=np.array([.998, .995]), rotation_correction_norm=.005,
        displacement_norm_au=12.3, displacement_projection_residual_au=.1,
    )


def _same_lines(test, replay, reference):
    for name in (
        "initial_quanta", "final_quanta", "photon_energy_hartree", "population", "transition_dipole_au",
        "dipole_strength_au2", "condon_transition_dipole_au",
    ):
        np.testing.assert_array_equal(getattr(replay, name), getattr(reference, name), err_msg=name)
    test.assertEqual(replay.initial_population_coverage, reference.initial_population_coverage)
    test.assertEqual(replay.final_dipole_strength_coverage, reference.final_dipole_strength_coverage)
    test.assertEqual(replay.positive_photon_moments, reference.positive_photon_moments)


class HarmonicArchiveTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "prepared.npz"
        self.parameters = _model()
        self.dipole = np.array([.08, .01, -.02])
        self.slopes = np.array([[.002, .001, 0], [0, -.002, .001]])
        self.masses = np.array([2., 15.994915, 1.007825])
        self.geometry = np.array([[0., 0., 0.], [.2, 1.3, 0.], [1.4, .1, .2]])
        self.symbols = ("H", "O", "H")
        self.method = "two harmonic oscillators with retained signed dipoles"

    def save(self, **options):
        save_harmonic_model(self.path, self.parameters, self.dipole, electronic_method=self.method, **options)

    def electronic(self, **changes):
        return replace(ElectronicPreparation(
            ground_coordinates_bohr=self.geometry, excited_coordinates_bohr=self.geometry + .011,
            model=self.parameters, transition_dipole_au=self.dipole, dipole_derivatives_au=self.slopes,
            evaluate=Mock(side_effect=AssertionError("electronic evaluation during replay")),
            diagnostics={"minimum_tracking_overlap": .95, "ht": {"route": "synthetic"}},
            ground_energy_hartree=-75.0, excited_energy_hartree=-74.881,
            alternate_ground_coordinates_bohr=(), alternate_excited_coordinates_bohr=(), masses_amu=self.masses,
            transition_dipole_at_excited_au=np.array([.08, .02, -.01]),
        ), **changes)

    def test_round_trip_fc_and_ht_at_zero_and_finite_temperature(self):
        for derivatives in (None, self.slopes):
            self.save(dipole_derivatives_au=derivatives, metadata={
                "atom_symbols": self.symbols, "atom_masses_amu": self.masses, "ground_coordinates_bohr": self.geometry,
                "qualification": {"min_overlap": .99},
            })
            model = load_harmonic_model(self.path)
            self.assertEqual(model.metadata["schema_version"], 1)
            self.assertEqual(model.metadata["archive_exporter_versions"]["numpy"], np.__version__)
            self.assertNotIn("electronic_backend_distributions", model.metadata["source"])
            self.assertEqual(model.metadata["source"]["atom_masses_amu"], self.masses.tolist())
            self.assertEqual(model.metadata["source"]["qualification"], {"min_overlap": .99})
            np.testing.assert_array_equal(model.parameters.rotation, self.parameters.rotation)
            for temperature in (0.0, 298.15):
                with self.subTest(temperature=temperature, ht=derivatives is not None):
                    reference = run_prepared_ah(
                        self.parameters, self.dipole, electronic_method=self.method, dipole_derivatives_au=derivatives,
                        temperature_kelvin=temperature,
                    )
                    replay = model.run(temperature_kelvin=temperature)
                    self.assertEqual(replay.diagnostics["electronic_validation"], "caller_supplied")
                    self.assertEqual(replay.diagnostics["electronic_method"], self.method)
                    self.assertEqual(replay.model_used, reference.model_used)
                    properties = replay.physical_properties
                    self.assertEqual(properties.pop("atom_symbols"), list(self.symbols))
                    structure = properties.pop("molecular_structure")
                    self.assertEqual(structure["atom_symbols"], list(self.symbols))
                    np.testing.assert_array_equal(structure["ground_coordinates_bohr"], self.geometry)
                    np.testing.assert_array_equal(structure["atom_masses_amu"], self.masses)
                    self.assertNotIn("excited_coordinates_bohr", structure)
                    self.assertEqual(properties, reference.physical_properties)
                    for direction in ("absorption", "emission"):
                        _same_lines(self, replay.spectra[direction], reference.spectra[direction])

    def test_independent_emission_origin_and_slopes(self):
        dipole1 = np.array([-.025, .075, .004])
        slopes1 = np.array([[.001, -.004, 0], [-.003, 0, -.002]])
        for derivatives in (None, slopes1):
            self.save(dipole_derivatives_au=self.slopes, emission_transition_dipole_au=dipole1,
                      emission_dipole_derivatives_au=derivatives)
            m = self.parameters
            for temperature in (0., 298.15):
                replay = run_harmonic_archive(self.path, temperature_kelvin=temperature, coverage=.98)
                for direction in ("absorption", "emission"):
                    reverse = direction == "emission"
                    with self.subTest(process=direction, temperature=temperature, emission_ht=derivatives is not None):
                        basis = replay.diagnostics["basis_attempts"][direction][-1]
                        result = harmonic_spectrum(
                            m.excited_frequencies_hartree if reverse else m.ground_frequencies_hartree,
                            m.ground_frequencies_hartree if reverse else m.excited_frequencies_hartree,
                            gap_00_hartree=-m.gap_00_hartree if reverse else m.gap_00_hartree,
                            rotation=m.rotation.T if reverse else m.rotation,
                            shift_au=-m.rotation.T @ m.shift_au if reverse else m.shift_au,
                            transition_dipole_au=dipole1 if reverse else self.dipole,
                            dipole_derivatives_au=derivatives if reverse else self.slopes,
                            temperature_kelvin=temperature, process=direction,
                            initial_max_quanta=basis["initial_max_quanta"], final_max_quanta=basis["final_max_quanta"],
                        )
                        _same_lines(self, replay.spectra[direction], result)

    def test_trace_matches_tight_sticks_for_shared_and_independent_ht_expansions(self):
        p = self.parameters
        excited_dipole = np.array([-.03, .025, -.06])
        excited_slopes = np.array([[0, .003, -.004], [.002, -.001, 0]])
        for independent in (False, True):
            emission_options = dict(
                emission_transition_dipole_au=excited_dipole, emission_dipole_derivatives_au=excited_slopes,
            ) if independent else {}
            self.save(dipole_derivatives_au=self.slopes, **emission_options)
            with patch.object(AdiabaticHessianParameters, "spectrum", side_effect=AssertionError("enumerated sticks")):
                run = run_harmonic_archive(
                    self.path, spectral_engine="trace", temperature_kelvin=298.15, sigma_cm_inverse=40,
                    max_quanta=0, max_overlaps=1,
                )
            self.assertEqual(run.spectra, {})
            self.assertNotIn("basis_attempts", run.diagnostics)
            for direction in ("absorption", "emission"):
                emission = direction == "emission"
                inverse_shift = -p.rotation.T @ p.shift_au
                if emission and independent:
                    dipole, slopes = excited_dipole, excited_slopes
                elif emission:
                    dipole, slopes = self.dipole + inverse_shift @ self.slopes, p.rotation @ self.slopes
                else:
                    dipole, slopes = self.dipole, self.slopes
                initial, final = p.ground_frequencies_hartree, p.excited_frequencies_hartree
                if emission:
                    initial, final = final, initial
                sticks = harmonic_spectrum(
                    initial, final,
                    gap_00_hartree=-p.gap_00_hartree if emission else p.gap_00_hartree,
                    rotation=p.rotation.T if emission else p.rotation, shift_au=inverse_shift if emission else p.shift_au,
                    transition_dipole_au=dipole, dipole_derivatives_au=slopes, temperature_kelvin=298.15,
                    process=direction, initial_max_quanta=14, final_max_quanta=22,
                )
                energy = sticks.photon_energy_hartree
                strengths = sticks.population * sticks.dipole_strength_au2
                positive = energy > 0
                report = run.moments[direction]
                for order, moment in enumerate(report.moments):
                    weighted = strengths * energy**order
                    self.assertIsNotNone(moment.positive_photon_moment)
                    np.testing.assert_allclose(moment.positive_photon_moment, weighted[positive].sum(), rtol=1e-7)
                profile = run.profiles[direction]
                order = 3 if emission else 1
                expected = (strengths[positive] * energy[positive]**order).sum()
                np.testing.assert_allclose(profile.step_cm_inverse * profile.photon_weighted_density_per_cm_inverse.sum(),
                                           expected, rtol=1e-8)
                index = int(np.argmax(profile.photon_weighted_density_per_cm_inverse))
                wn = profile.wavenumber_cm_inverse[index]
                displacement_in_sigma = (energy[positive] * HARTREE_TO_WAVENUMBER - wn) / 40
                gaussian = np.exp(-0.5 * displacement_in_sigma**2) / (40 * np.sqrt(2 * np.pi))
                np.testing.assert_allclose(profile.photon_weighted_density_per_cm_inverse[index],
                                           (strengths[positive] * energy[positive]**order) @ gaussian, rtol=1e-8)
                if emission:
                    power_scale = _EINSTEIN_A_FACTOR * _HARTREE_TO_JOULE
                    power = profile.vacuum_radiant_power_density_w_per_cm_inverse
                    expected_power = power_scale * ((strengths[positive] * energy[positive]**4) @ gaussian)
                    np.testing.assert_allclose(power[index], expected_power, rtol=1e-8)

    def test_trace_exact_threshold_and_dark_model(self):
        frequencies = self.parameters.ground_frequencies_hartree
        parameters = replace(
            self.parameters, excited_frequencies_hartree=frequencies, gap_00_hartree=frequencies[0],
            shift_au=np.zeros(2), rotation=np.eye(2),
        )
        result = run_prepared_ah(
            parameters, self.dipole, electronic_method=self.method, dipole_derivatives_au=self.slopes,
            process="emission", temperature_kelvin=500, spectral_engine="trace", sigma_cm_inverse=35,
        )
        # Identical undisplaced surfaces give one Condon origin and two HT
        # sidebands per mode, with ladder strengths n+1 and n respectively.
        occupancy = 1 / np.expm1(frequencies / (_KB_HARTREE_PER_K * 500))
        slope_strength = np.sum(self.slopes**2, axis=1) / (2 * frequencies)
        origin = frequencies[0]
        energy = np.r_[origin, origin - frequencies, origin + frequencies]
        weight = np.r_[self.dipole @ self.dipole, slope_strength * (occupancy + 1), slope_strength * occupancy]
        self.assertGreater(weight[energy == 0].sum(), 0)
        self.assertGreater(weight[energy < 0].sum(), 0)
        for order, moment in enumerate(result.moments["emission"].moments):
            weighted = weight * energy**order
            np.testing.assert_allclose(moment.all_line_moment, weighted.sum(), rtol=1e-11)
            np.testing.assert_allclose(moment.positive_photon_moment, weighted[energy > 0].sum(), rtol=1e-11)
        dark = run_prepared_ah(
            parameters, np.zeros(3), electronic_method=self.method, process="emission", spectral_engine="trace",
        )
        band = dark.physical_properties["spectra"]["emission"]
        self.assertIsNone(band["profile"]["gaussian_grid"]["peak"])
        self.assertEqual(band["trace_moments"]["vacuum_radiative_rate_s_inverse"], 0)
        self.assertEqual(band["trace_moments"]["vacuum_radiant_power_w_per_excited_molecule"], 0)
        self.assertIsNone(band["trace_moments"]["vacuum_radiative_lifetime_s"])

    def test_trace_cli_live_and_replay_agree_and_use_wavelength_jacobian(self):
        xyz = self.root / "input.xyz"
        xyz.write_text("3\nsynthetic\nH 0 0 0\nO 0 0 1\nH 0 1 0\n", encoding="utf-8")
        live = self.root / "live"
        replay = self.root / "replay"
        checkpoint = self.root / "checkpoints"
        options = ["--spectral-engine", "trace", "--temperature", "298.15", "--sigma", "60", "--max-overlaps", "1"]
        with (
            patch("pyscf_esd.electronic_workflow.prepare_electronic", return_value=self.electronic()) as prepare,
            redirect_stderr(StringIO()), redirect_stdout(StringIO()),
        ):
            self.assertEqual(main([
                str(xyz), "--model", "ah", "--output", str(live), "--harmonic-archive", str(self.path),
                "--optimizer", "cartesian", "--root-following", "character", "--optimization-checkpoint", str(checkpoint),
                *options,
            ]), 0)
            self.assertEqual(prepare.call_args.kwargs["optimizer"], "cartesian")
            self.assertEqual(prepare.call_args.kwargs["root_following"], "character")
            self.assertEqual(prepare.call_args.kwargs["optimization_checkpoint"], checkpoint)
            prepare.side_effect = AssertionError("replay called electronic preparation")
            self.assertEqual(main(["--replay", str(self.path), "--output", str(replay), *options]), 0)
            self.assertEqual(prepare.call_count, 1)
        props = json.loads((replay / "properties.json").read_text(encoding="utf-8"))
        live_props = json.loads((live / "properties.json").read_text(encoding="utf-8"))
        self.assertEqual(props["spectra"], live_props["spectra"])
        self.assertEqual(list(replay.glob("*sticks*")), [])
        for direction, band in props["spectra"].items():
            self.assertNotIn("line_count", band)
            self.assertNotIn("assignment_scheme", band)
            wn_path = replay / f"{direction}_absolute_profile.csv"
            wave_path = replay / f"{direction}_wavelength_profile.csv"
            self.assertEqual(wn_path.read_bytes(), (live / wn_path.name).read_bytes())
            wn_data = np.loadtxt(wn_path, delimiter=",", skiprows=1)
            wn_positive = wn_data[wn_data[:, 0] > 0][::-1]
            wavelengths = np.loadtxt(wave_path, delimiter=",", skiprows=1)
            np.testing.assert_allclose(wavelengths[:, 0], 1e7 / wn_positive[:, 0])
            jacobian = wn_positive[:, 0]**2 / 1e7
            np.testing.assert_allclose(wavelengths[:, 2], wn_positive[:, 1] * jacobian, rtol=1e-14, atol=0)
            if direction == "emission":
                np.testing.assert_allclose(wavelengths[:, 3], wn_positive[:, 2] * jacobian, rtol=1e-14, atol=0)

    def test_trace_cli_grid_failure_keeps_qualified_moments_and_exits_two(self):
        self.save(dipole_derivatives_au=self.slopes)
        output = self.root / "result"
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            status = main([
                "--replay", str(self.path), "--spectral-engine", "trace", "--process", "absorption",
                "--sigma", "0.001", "--output", str(output),
            ])
        self.assertEqual(status, 2)
        props = json.loads((output / "properties.json").read_text(encoding="utf-8"))
        absorption = props["spectra"]["absorption"]
        self.assertEqual(absorption["moment_status"], "qualified")
        self.assertEqual(absorption["profile_status"], "unavailable")
        self.assertIn("max_grid_points", absorption["profile_reason"])
        self.assertGreater(absorption["trace_moments"]["population_weighted_oscillator_strength_sum"], 0)
        self.assertEqual(list(output.glob("*.csv")), [])

    def test_trace_cli_moments_only_and_replay_rejects_optimizer_options(self):
        self.save()
        output = self.root / "result"
        options = ["--replay", str(self.path), "--output", str(output), "--spectral-engine", "trace", "--sigma", "0"]
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as rejected:
                main([*options, "--optimizer", "auto"])
            self.assertEqual(rejected.exception.code, 2)
            self.assertFalse(output.exists())
            with patch("pyscf_esd.workflow.thermal_harmonic_spectrum", side_effect=AssertionError("sampled a grid")):
                self.assertEqual(main(options), 0)
        props = json.loads((output / "properties.json").read_text(encoding="utf-8"))
        self.assertEqual(props["spectra"]["emission"]["profile_status"], "not_requested")
        self.assertGreater(props["spectra"]["emission"]["trace_moments"]["vacuum_radiative_rate_s_inverse"], 0)
        self.assertFalse(list(output.glob("*.csv")))

    def test_trace_cli_withheld_rate_keeps_profile_and_unbroadened_all_line_moments(self):
        frequencies = self.parameters.ground_frequencies_hartree
        parameters = replace(
            self.parameters, excited_frequencies_hartree=frequencies, gap_00_hartree=frequencies[0],
            shift_au=np.array([np.sqrt(2 / frequencies[0]), 0]), rotation=np.eye(2),
        )
        save_harmonic_model(self.path, parameters, self.dipole, electronic_method=self.method)
        output = self.root / "result"
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            status = main([
                "--replay", str(self.path), "--spectral-engine", "trace", "--process", "emission",
                "--sigma", "25", "--output", str(output),
            ])
        self.assertEqual(status, 2)
        props = json.loads((output / "properties.json").read_text(encoding="utf-8"))
        emission = props["spectra"]["emission"]
        self.assertEqual(emission["profile_status"], "available")
        self.assertEqual(emission["moment_status"], "incomplete")
        trace = emission["trace_moments"]
        self.assertIsNone(trace["vacuum_radiative_rate_s_inverse"])
        self.assertIsNone(trace["vacuum_radiant_power_w_per_excited_molecule"])
        self.assertEqual(trace["moments"]["M3"]["status"], "withheld_relative_tolerance")
        self.assertLess(trace["moments"]["M3"]["all_line_moment"], 0)
        report = (output / "report.txt").read_text(encoding="utf-8")
        self.assertIn("Vacuum radiative rate  unavailable", report)
        self.assertIn("M3  all lines", report)
        self.assertTrue((output / "emission_absolute_profile.csv").is_file())
        self.assertEqual(list(output.glob("*sticks*")), [])

    def test_cpu_archive_recovers_incomplete_nuclear_run_at_changed_coverage(self):
        electronic = self.electronic()
        with patch("pyscf_esd.electronic_workflow.prepare_electronic", return_value=electronic) as prepare:
            with self.assertRaises(WorkflowIncomplete) as error:
                run_vibronic(self.symbols, self.geometry, model="ah", process="absorption", max_overlaps=1,
                             masses_amu=self.masses, harmonic_archive=self.path)
            self.assertEqual(error.exception.diagnostics["harmonic_archive_path"], str(self.path.resolve()))
            prepare.side_effect = AssertionError("electronic preparation during replay")
            replay = run_harmonic_archive(self.path, temperature_kelvin=298.15, coverage=.98)
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(replay.diagnostics["target_coverage"], .98)
        self.assertEqual(replay.physical_properties["target_coverage"], .98)
        self.assertEqual(replay.physical_properties["state_tracking"]["minimum_tracking_overlap"], .95)
        self.assertEqual(replay.diagnostics["electronic_validation"], "workflow_prepared")
        self.assertEqual(replay.diagnostics["electronic"]["minimum_tracking_overlap"], .95)
        self.assertEqual(replay.diagnostics["atom_masses_amu"], self.masses.tolist())
        self.assertEqual(replay.diagnostics["harmonic_reference"]["linear_ht_at_excited_minimum"]["direct_dipole_au"],
                         electronic.transition_dipole_at_excited_au.tolist())
        self.assertEqual(set(replay.spectra), {"absorption", "emission"})
        electronic.evaluate.assert_not_called()

    def test_gpu_ah_source_archive_precedes_screen_and_tracks_electronic_retry(self):
        electronic = self.electronic(dipole_derivatives_au=None)
        attempts = []

        def screen(_, *, progress=None):
            archive = load_harmonic_model(self.path)
            attempts.append(archive.metadata["source"]["settings"]["xc"])
            if len(attempts) == 1:
                raise UnstableReferenceError("restricted_to_unrestricted", "direct cuts")
            return SimpleNamespace(diagnostics={"status": "unsupported", "reasons": ["multiple wells"]})

        with (patch("pyscf_esd.gpu_adiabatic.prepare_gpu_electronic", return_value=electronic) as prepare,
              patch("pyscf_esd.automatic_anharmonic.prepare_anharmonic", side_effect=screen),
              patch("pyscf_esd.workflow._backend_versions", return_value={"gpu4pyscf-cuda12x": "test"}),
              self.assertRaisesRegex(WorkflowIncomplete, "multiple wells")):
            run_vibronic(self.symbols, self.geometry, backend="gpu", solvent="water", model="auto",
                         fallback_xc=("b3lyp",), harmonic_archive=self.path)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(attempts, ["pbe0", "b3lyp"])
        model = load_harmonic_model(self.path)
        source = model.metadata["source"]
        self.assertEqual(source["dipole_model"], "condon_ground_minimum")
        self.assertEqual(source["workflow_requested"], "auto")
        self.assertEqual(source["electronic_backend"], "gpu")
        self.assertEqual(source["solvent"], "water")
        self.assertEqual(source["electronic_backend_distributions"], {"gpu4pyscf-cuda12x": "test"})
        self.assertEqual([item["status"] for item in source["reference_attempts"]], ["unstable", "harmonic_prepared"])
        self.assertIn("density fitted", model.metadata["electronic_method"])
        replay = model.run()
        self.assertEqual(replay.model_used, "ah_fc")
        harmonic = replay.physical_properties["harmonic_reference"]
        np.testing.assert_array_equal(harmonic["direct_transition_dipole_at_excited_au"], electronic.transition_dipole_at_excited_au)
        np.testing.assert_array_equal(harmonic["modeled_emission_dipole_at_excited_au"], electronic.transition_dipole_au)
        self.assertEqual(harmonic["emission_operator_source"], "condon_from_ground")

    def test_gpu_vg_uses_equal_curvature_representation(self):
        p = self.parameters
        vg_model = VerticalGradientParameters(
            p.ground_frequencies_hartree, p.shift_au, p.gap_00_hartree, self.dipole, .003,
            p.ground_cartesian_mode_derivatives_au,
        )

        def prepare(symbols, coordinates, settings, **options):
            pcm = SimpleNamespace(method="C-PCM", equilibrium_solvation=True, get_eps=lambda: 78.3553,
                                  lebedev_order=29, surface_discretization_method="SWIG", vdw_scale=1.2, r_probe=0.)
            center = SimpleNamespace(
                scf_residual=1e-11, attempts=(ScfAttempt("synthetic", True, 1e-11, True),), tda_residuals=np.array([1e-9]),
                tda_route="synthetic", excitation_energies_hartree=np.array([.123]), settings=settings,
                excited_grid_response=True, ground_energy_hartree=-75.0, transition_dipoles_au=np.array([self.dipole]),
                amplitudes=-np.arange(1., 7.).reshape(1, 2, 3) / np.sqrt(182),
                _mean_field=SimpleNamespace(with_solvent=pcm),
            )
            return coordinates, CpuVibronicResult(
                center=center, target_index=0, model=vg_model, ground_gradient_hartree_per_bohr=np.zeros_like(coordinates),
                excited_gradient_hartree_per_bohr=np.ones_like(coordinates), energy_difference_gradient_hartree_per_bohr=None,
                ground_hessian_asymmetry_hartree_per_bohr2=0., excited_hessian_hartree_per_bohr2=None,
                hessian_asymmetry_hartree_per_bohr2=None, dipole_jacobian_au_per_bohr=None,
                normal_dipole_derivatives_au=None, displacements=(), masses_amu=options["masses_amu"],
            )

        with patch("pyscf_esd.gpu_adiabatic.prepare_gpu_vg", side_effect=prepare) as gpu:
            result = run_vibronic(self.symbols, self.geometry, backend="gpu", model="vg", temperature_kelvin=298.15,
                                  solvent="water", masses_amu=self.masses, harmonic_archive=self.path)
            replay = run_harmonic_archive(self.path, temperature_kelvin=298.15)
        self.assertEqual(gpu.call_count, 1)
        self.assertEqual(replay.model_used, "vg")
        self.assertEqual(replay.diagnostics["vibronic_terms"], result.diagnostics["vibronic_terms"])
        self.assertEqual(replay.physical_properties["harmonic_reference"], result.physical_properties["harmonic_reference"])
        for field in ("electronic_states", "molecular_structure", "vertical_gradient", "electronic_model", "electronic_method"):
            self.assertEqual(replay.physical_properties[field], result.physical_properties[field])
        center = replay.physical_properties["electronic_states"]["at_ground_minimum"]
        self.assertEqual(center["selected_singlet_root"], 1)
        self.assertEqual(replay.physical_properties["electronic_model"]["solvent_parameters"]["static_relative_permittivity"],
                         78.3553)
        self.assertIsNone(center["nearest_solved_root_gap_hartree"])
        np.testing.assert_array_equal(center["selected_transition_dipole_au"], self.dipole)
        np.testing.assert_allclose(center["transition_dipole_strengths_au2"], [self.dipole @ self.dipole])
        character, = center["dominant_orbital_pairs_by_root"]
        self.assertEqual(character["singlet_root"], 1)
        self.assertAlmostEqual(character["listed_weight_fraction"], 90 / 91)
        pairs = character["pairs"]
        self.assertEqual([(pair["occupied_mo"], pair["virtual_mo"]) for pair in pairs],
                         [(2, 5), (2, 4), (2, 3), (1, 5), (1, 4)])
        np.testing.assert_allclose([pair["weight_fraction"] for pair in pairs], np.square(np.arange(6, 1, -1)) / 91)
        self.assertNotIn("excited_coordinates_bohr", replay.diagnostics)
        archive = load_harmonic_model(self.path)
        np.testing.assert_array_equal(archive.parameters.ground_frequencies_hartree,
                                      archive.parameters.excited_frequencies_hartree)
        np.testing.assert_array_equal(archive.parameters.rotation, np.eye(2))
        for direction in ("absorption", "emission"):
            _same_lines(self, replay.spectra[direction], result.spectra[direction])

    def test_invalid_or_truncated_archives_fail_during_load(self):
        self.save()
        complete = self.path.read_bytes()
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = dict(archive.items())
        self.path.write_bytes(complete[:-21])
        with self.assertRaisesRegex(ValueError, "cannot read harmonic archive"):
            load_harmonic_model(self.path)
        header = json.loads(arrays["metadata_json"].tobytes())
        bad_version = np.frombuffer(json.dumps({**header, "schema_version": 2}).encode(), dtype=np.uint8)
        bad_conventions = np.frombuffer(json.dumps({**header, "conventions": {}}).encode(), dtype=np.uint8)
        for changes, message in (
            ({"metadata_json": bad_version}, "unsupported harmonic archive version"),
            ({"metadata_json": bad_conventions}, "invalid harmonic archive units"),
            ({"rotation": np.zeros((2, 2))}, "orthogonal Duschinsky"),
            ({"shift_au": np.zeros(3)}, "must have shape"),
            ({"shift_au": np.array([0, np.nan])}, "must be finite"),
            ({"transition_dipole_au": np.array([None], dtype=object)}, "allow_pickle=False"),
            ({"emission_dipole_derivatives_au": self.slopes}, "require an emission transition dipole"),
        ):
            with self.subTest(message=message):
                np.savez_compressed(self.path, **{**arrays, **changes})
                with self.assertRaisesRegex(ValueError, message):
                    load_harmonic_model(self.path)
        arrays.pop("transition_dipole_au")
        np.savez_compressed(self.path, **arrays)
        with self.assertRaisesRegex(ValueError, "invalid harmonic archive members"):
            load_harmonic_model(self.path)

    def test_interrupted_save_preserves_existing_archive(self):
        self.save()
        complete = self.path.read_bytes()

        def interrupted(stream, **arrays):
            stream.write(b"incomplete archive")
            raise OSError("simulated write failure")

        with patch("numpy.savez_compressed", side_effect=interrupted), self.assertRaisesRegex(OSError, "simulated"):
            self.save(dipole_derivatives_au=self.slopes)
        self.assertEqual(self.path.read_bytes(), complete)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_cli_replays_with_fresh_options_and_rejects_conflicting_switches(self):
        self.save(dipole_derivatives_au=self.slopes)
        output = self.root / "replay.esd"
        with (patch("sys.stdout"), patch("sys.stderr"),
              patch("pyscf_esd.cli.run_vibronic", side_effect=AssertionError("electronic calculation during replay"))):
            self.assertEqual(main(["--replay", str(self.path), "--output", str(output), "--process", "emission",
                                   "--temperature", "298.15", "--coverage", ".98", "--sigma", "0"]), 0)
            with self.assertRaises(SystemExit):
                main(["--replay", str(self.path), "--backend", "cpu"])
            xyz = str(self.root / "sample.xyz")
            for archive, collision_output in (
                (xyz, output), (str(self.root / "new.esd" / "model.npz"), self.root / "new.esd"),
                (str(self.root / "model.npz"), self.root / "model.npz" / "results"),
            ):
                with self.assertRaises(SystemExit):
                    main([xyz, "--harmonic-archive", archive, "--output", str(collision_output)])
        report = json.loads((output / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["input_harmonic_archive"], str(self.path.resolve()))
        self.assertEqual(report["diagnostics"]["target_coverage"], .98)
        self.assertEqual(set(report["spectra"]), {"emission"})
