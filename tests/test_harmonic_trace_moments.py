"""Independent line sums for the experimental harmonic trace moments."""

from dataclasses import replace
import json
from math import exp, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pyscf_esd import format_physical_report, write_physical_report
from pyscf_esd.harmonic import _KB_HARTREE_PER_K, harmonic_spectrum
from pyscf_esd.harmonic_trace_moments import harmonic_trace_moments
from pyscf_esd.spectral_properties import HARTREE_TO_WAVENUMBER, spectral_line_properties
from pyscf_esd.thermal_separable import thermal_harmonic_spectrum


def _poisson_weights(mean):
    probabilities = np.empty(64)
    probabilities[0] = exp(-mean)
    for quanta in range(1, len(probabilities)):
        probabilities[quanta] = probabilities[quanta - 1] * mean / quanta
    return probabilities


def _displaced_sidebands(omega, huang_rhys, photon_origin, sign, temperature_kelvin):
    occupation = 0 if temperature_kelvin == 0 else 1 / np.expm1(omega / (_KB_HARTREE_PER_K * temperature_kelvin))
    upward = _poisson_weights(huang_rhys * (1 + occupation))
    downward = _poisson_weights(huang_rhys * occupation)
    # The thermal sideband index is the difference of two Poisson variables.
    weights = np.convolve(upward, downward[::-1])
    energies = photon_origin + (np.arange(len(weights)) - len(downward) + 1) * sign * omega
    return energies, weights


class HarmonicTraceMomentTests(unittest.TestCase):
    def test_report_roundtrip_preserves_qualification_and_nonfinite_bounds(self):
        trace = harmonic_trace_moments(
            [0.01], [0.01], gap_00_hartree=-0.1, transition_dipole_au=[2j, 0, 0], process="emission",
        )
        props = trace.physical_properties
        self.assertEqual(props["model_used"], "harmonic_trace_moments")
        self.assertEqual(props["photon_origin_00_hartree"], 0.1)
        for n in range(5):
            moment = props["moments"][f"M{n}"]
            self.assertEqual(moment["status"], "within_requested_tolerance")
            self.assertEqual(moment["nonpositive_tail_upper_bound"], 0.0)
            self.assertAlmostEqual(moment["positive_photon_moment"], 4 * 0.1**n)
        rate = props["vacuum_radiative_rate_s_inverse"]
        self.assertAlmostEqual(props["vacuum_radiative_lifetime_s"] * rate, 1.0)
        np.testing.assert_allclose(props["vacuum_radiant_power_w_per_excited_molecule"],
                                   rate * 0.1 * 4.3597447222060e-18, rtol=1e-14, atol=0)

        unresolved = replace(trace.moments[3], nonpositive_tail_upper_bound=float("inf"),
                             positive_photon_error_estimate=float("inf"), positive_photon_moment=None)
        trace = replace(trace, moments=(*trace.moments[:3], unresolved, trace.moments[4]))
        props = trace.physical_properties
        self.assertIsNone(props["vacuum_radiative_rate_s_inverse"])
        self.assertIsNone(props["vacuum_radiative_lifetime_s"])
        self.assertIsNotNone(props["vacuum_radiant_power_w_per_excited_molecule"])
        self.assertEqual(props["moments"]["M3"]["status"], "withheld_relative_tolerance")
        self.assertIsNone(props["moments"]["M3"]["nonpositive_tail_upper_bound"])
        self.assertIsNone(props["moments"]["M3"]["positive_photon_error_estimate"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            write_physical_report(trace, path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, props)
            self.assertEqual(format_physical_report(loaded), format_physical_report(trace))

    def assert_matches_line_sums(self, report, energies, weights):
        positive = energies > 0
        for moment in report.moments:
            with self.subTest(order=moment.order):
                weighted = weights * energies**moment.order
                reference = float(weighted.sum())
                clipped = float(weighted[positive].sum())
                omitted = float(np.abs(weighted[~positive]).sum())
                self.assertLessEqual(abs(moment.all_line_moment - reference), moment.numerical_error_estimate)
                self.assertGreaterEqual(moment.nonpositive_tail_upper_bound, omitted)
                if moment.positive_photon_moment is not None:
                    self.assertLessEqual(abs(moment.positive_photon_moment - clipped), moment.positive_photon_error_estimate)
                    self.assertLessEqual(moment.positive_photon_error_estimate, report.relative_tolerance * clipped)

    def test_poisson_and_thermal_skellam_sidebands(self):
        omega, huang_rhys, photon_origin = 0.004, 1.3, 0.12
        for temperature in (0.0, 800.0):
            for process, sign in (("absorption", 1), ("emission", -1)):
                with self.subTest(process=process, temperature=temperature):
                    energies, weights = _displaced_sidebands(omega, huang_rhys, photon_origin, sign, temperature)
                    report = harmonic_trace_moments(
                        [omega], [omega], gap_00_hartree=sign * photon_origin, process=process,
                        temperature_kelvin=temperature, transition_dipole_au=[1j, 0, 0], shift_au=[sqrt(2 * huang_rhys / omega)],
                    )
                    self.assert_matches_line_sums(report, energies, weights)
                    self.assertTrue(all(moment.positive_photon_moment is not None for moment in report.moments))

    def test_small_gap_emission_withholds_rate_and_power(self):
        omega = 0.01
        energies, weights = _displaced_sidebands(omega, 1.0, omega, -1, 0.0)
        report = harmonic_trace_moments(
            [omega], [omega], gap_00_hartree=-omega, transition_dipole_au=[1, 0, 0],
            shift_au=[sqrt(2 / omega)], process="emission",
        )
        np.testing.assert_allclose(report.moments[3].all_line_moment, -omega**3, rtol=1e-12, atol=0)
        self.assertAlmostEqual(float(weights[energies > 0] @ energies[energies > 0]**3), exp(-1) * omega**3)
        self.assert_matches_line_sums(report, energies, weights)
        self.assertIsNone(report.moments[0].positive_photon_moment)
        self.assertIsNone(report.population_weighted_einstein_a_s_inverse)
        self.assertIsNone(report.population_weighted_radiant_power_w)
        self.assertEqual(report.physical_properties["moments"]["M3"]["status"], "withheld_relative_tolerance")

    def test_zero_photon_origin_has_different_strength_and_weight_cutoffs(self):
        omega = 0.01
        for process, sign in (("absorption", 1), ("emission", -1)):
            energies, weights = _displaced_sidebands(omega, 0.7, 0.0, sign, 0.0)
            report = harmonic_trace_moments(
                [omega], [omega], gap_00_hartree=0.0, transition_dipole_au=[1, 0, 0],
                shift_au=[sqrt(1.4 / omega)], process=process,
            )
            self.assert_matches_line_sums(report, energies, weights)
            if process == "absorption":
                self.assertGreaterEqual(report.moments[0].nonpositive_tail_upper_bound, exp(-0.7))
                self.assertIsNone(report.moments[0].positive_photon_moment)
                self.assertGreater(report.population_weighted_oscillator_strength, 0)
            else:
                self.assertEqual(report.moments[0].positive_photon_moment, 0)
                self.assertEqual(report.population_weighted_einstein_a_s_inverse, 0)
                self.assertEqual(report.population_weighted_radiant_power_w, 0)

    def test_tolerance_can_reject_differentiation_even_without_a_tail(self):
        report = harmonic_trace_moments(
            [0.01], [0.01], gap_00_hartree=0.2, transition_dipole_au=[1, 0, 0],
            shift_au=[sqrt(2 / 0.01)], relative_tolerance=1e-15,
        )
        moment = report.moments[1]
        self.assertAlmostEqual(moment.all_line_moment, 0.21)
        self.assertEqual(moment.nonpositive_tail_upper_bound, 0)
        self.assertGreater(moment.numerical_error_estimate, report.relative_tolerance * moment.all_line_moment)
        self.assertIsNone(report.population_weighted_oscillator_strength)
        self.assertIsNone(report.physical_properties["population_weighted_oscillator_strength_sum"])

    def test_identical_curvature_linear_ht_and_complex_condon_at_threshold(self):
        omega, temperature = 0.004, 730.0
        occupation = 1 / np.expm1(omega / (_KB_HARTREE_PER_K * temperature))
        for photon_origin in (omega, 0.5 * omega, 0.0):
            with self.subTest(photon_origin=photon_origin):
                report = harmonic_trace_moments(
                    [omega], [omega], gap_00_hartree=-photon_origin, transition_dipole_au=[2j, 0, 0],
                    dipole_derivatives_au=[[(1 + 1j) * sqrt(omega), 0, 0]], process="emission",
                    temperature_kelvin=temperature,
                )
                energies = np.array([photon_origin, photon_origin - omega, photon_origin + omega])
                strength = np.array([4.0, 1 + occupation, occupation])
                self.assert_matches_line_sums(report, energies, strength)
                self.assertTrue(all(moment.positive_photon_moment is not None for moment in report.moments))

    def test_identical_condon_and_dark_cases(self):
        omega = 0.004
        for amplitude in (2j, 0.0, 1e-25j):
            for energy in (0.0, 0.2):
                with self.subTest(amplitude=amplitude, energy=energy):
                    report = harmonic_trace_moments(
                        [omega], [omega], gap_00_hartree=energy, transition_dipole_au=[amplitude, 0, 0],
                        temperature_kelvin=298.15,
                    )
                    self.assert_matches_line_sums(report, np.array([energy]), np.array([abs(amplitude)**2]))
                    self.assertEqual(report.moments[0].all_line_moment, abs(amplitude)**2)
        with self.assertRaisesRegex(ValueError, "thermal dipole closure is below"):
            harmonic_trace_moments([omega], [omega], gap_00_hartree=0.2, transition_dipole_au=[1e-200j, 0, 0])

    def test_unequal_curvature_cutoff_mgf_stays_inside_the_physical_domain(self):
        omega_i, omega_f, photon_origin = 0.003, 0.013, 0.037
        squeezing = (omega_i - omega_f) / (omega_i + omega_f)
        probabilities = np.empty(64)
        probabilities[0] = sqrt(1 - squeezing**2)
        for pair in range(1, len(probabilities)):
            probabilities[pair] = probabilities[pair - 1] * (2 * pair - 1) / (2 * pair) * squeezing**2
        energies = photon_origin - 2 * omega_f * np.arange(len(probabilities))
        report = harmonic_trace_moments(
            [omega_i], [omega_f], gap_00_hartree=-photon_origin, transition_dipole_au=[1, 0, 0], process="emission",
        )
        self.assert_matches_line_sums(report, energies, probabilities)
        self.assertIsNone(report.population_weighted_einstein_a_s_inverse)

    def test_accumulation_and_physical_unit_conversion_range(self):
        omega, amplitude = 0.02, sqrt(1.5e307)
        with self.assertRaisesRegex(ValueError, "harmonic trace moments exceed the numerical range"):
            harmonic_trace_moments(
                [omega], [omega], gap_00_hartree=1.8, transition_dipole_au=[amplitude, 0, 0],
                dipole_derivatives_au=[[sqrt(2 * omega) * amplitude, 0, 0]],
            )
        report = harmonic_trace_moments(
            [omega], [omega], gap_00_hartree=-1.0, transition_dipole_au=[1e150, 0, 0], process="emission",
        )
        self.assertIsNotNone(report.moments[3].positive_photon_moment)
        self.assertIsNone(report.population_weighted_einstein_a_s_inverse)
        self.assertIsNotNone(report.population_weighted_radiant_power_w)
        self.assertIsNone(report.physical_properties["vacuum_radiative_rate_s_inverse"])
        json.dumps(report.physical_properties, allow_nan=False)

    def test_mixed_complex_ht_matches_converged_sticks_and_all_quanta_profile(self):
        theta = 0.32
        initial, final = [0.006, 0.009], [0.0068, 0.008]
        rotation = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        dipole = np.array([0.4 + 0.2j, -0.3 - 0.1j, 0.2j])
        derivatives = np.array([[0.03 - 0.07j, 0.01 + 0.09j, 0.03j], [-0.02 + 0.01j, 0.01, 0.04 - 0.02j]])
        phase = np.exp(0.73j)
        for process, sign, order in (("absorption", 1, 1), ("emission", -1, 3)):
            options = dict(gap_00_hartree=sign * 0.16, process=process, temperature_kelvin=380.0,
                           rotation=rotation, shift_au=[4.0, -3.0])
            amplitudes = dict(transition_dipole_au=dipole, dipole_derivatives_au=derivatives)
            report = harmonic_trace_moments(initial, final, **options, **amplitudes)
            rotated = harmonic_trace_moments(
                initial, final, **options, transition_dipole_au=phase * dipole, dipole_derivatives_au=phase * derivatives,
            )
            sticks = harmonic_spectrum(initial, final, initial_max_quanta=10, final_max_quanta=24, **options, **amplitudes)
            profile = thermal_harmonic_spectrum(
                initial, final, fwhm_cm_inverse=80, step_cm_inverse=1.0, **options, **amplitudes,
            )
            for moment in report.moments:
                self.assertIsNotNone(moment.positive_photon_moment)
                reference = sticks.thermal_strength_au2 @ sticks.photon_energy_hartree**moment.order
                np.testing.assert_allclose(moment.positive_photon_moment, reference, rtol=1e-9, atol=0)
                np.testing.assert_allclose(moment.all_line_moment, rotated.moments[moment.order].all_line_moment, rtol=1e-12, atol=0)
            np.testing.assert_allclose(
                report.moments[order].positive_photon_moment, profile.positive_photon_weighted_strength, rtol=1e-8, atol=0,
            )
            expected_centroid = report.moments[order + 1].positive_photon_moment / report.moments[order].positive_photon_moment
            np.testing.assert_allclose(profile.centroid_cm_inverse, HARTREE_TO_WAVENUMBER * expected_centroid, rtol=1e-8, atol=0)
            physical = spectral_line_properties(sticks, process)
            if process == "absorption":
                np.testing.assert_allclose(report.population_weighted_oscillator_strength,
                                           physical.population_weighted_oscillator_strength.sum(), rtol=1e-9, atol=0)
            else:
                np.testing.assert_allclose(report.population_weighted_einstein_a_s_inverse,
                                           physical.population_weighted_einstein_a_s_inverse.sum(), rtol=1e-9, atol=0)
                np.testing.assert_allclose(report.population_weighted_radiant_power_w,
                                           physical.population_weighted_radiant_power_w.sum(), rtol=1e-9, atol=0)


if __name__ == "__main__":
    unittest.main()
