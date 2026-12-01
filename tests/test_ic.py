"""Independent derivative and prepared replay checks for harmonic IC."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
import json
from math import factorial, lgamma
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.polynomial.hermite import hermder, hermval
from numpy.polynomial.legendre import leggauss

from pyscf_esd import (
    ICBroadening, ICChannel, ICPreparation, ISCBroadening, ISCChannel,
    load_ic_channel, prepare_ic_channel, run_prepared_ic, run_prepared_isc, save_ic_channel,
)
from pyscf_esd.cli import main


_CM_PER_HARTREE = 219474.6313632
_ATOMIC_TIME_S = 2.4188843265864e-17
_KB_HARTREE_PER_K = 3.166811563e-6


def _rate_factor(mismatch_hartree, width_cm, kind="gaussian"):
    mismatch = mismatch_hartree * _CM_PER_HARTREE / width_cm
    if kind == "gaussian":
        density_per_cm = np.exp(-0.5 * mismatch**2) / (width_cm * np.sqrt(2 * np.pi))
    else:
        density_per_cm = 1 / (np.pi * width_cm * (1 + mismatch**2))
    return 2 * np.pi * _CM_PER_HARTREE / _ATOMIC_TIME_S * density_per_cm


def _states(cutoff):
    return np.array([state for state in product(range(cutoff + 1), repeat=2) if sum(state) <= cutoff])


def _mode_functions(coordinate, omega, highest_level):
    x = coordinate * np.sqrt(omega)
    gaussian = (omega / np.pi)**0.25 * np.exp(-x**2 / 2)
    values = []
    derivatives = []
    for level in range(highest_level + 1):
        coefficients = [0] * level + [1]
        hermite = hermval(x, coefficients)
        normalized_gaussian = gaussian / np.sqrt(float(2**level * factorial(level)))
        values.append(normalized_gaussian * hermite)
        derivatives.append(normalized_gaussian * np.sqrt(omega) * (hermval(x, hermder(coefficients)) - x * hermite))
    return np.array(values), np.array(derivatives)


def _quadrature_rate(channel, states_i, weights, width, *, final_cutoff=16, quadrature_order=76):
    """Differentiate normalized coordinate wavefunctions before integrating."""
    omega_i, omega_f = channel.initial_frequencies_hartree, channel.final_frequencies_hartree
    states_f = _states(final_cutoff)
    points, axis_weights = leggauss(quadrature_order)
    radius = 11 / np.sqrt(min(omega_i.min(), omega_f.min())) + np.linalg.norm(channel.shift_au)
    axis = points * radius
    coordinates_i = np.column_stack([grid.ravel() for grid in np.meshgrid(axis, axis, indexing="ij")])
    coordinates_f = coordinates_i @ channel.rotation.T + channel.shift_au
    quadrature_weights = np.outer(axis_weights, axis_weights).ravel() * radius**2
    first, derivative_first = _mode_functions(coordinates_i[:, 0], omega_i[0], states_i[:, 0].max())
    second, derivative_second = _mode_functions(coordinates_i[:, 1], omega_i[1], states_i[:, 1].max())
    first_f, _ = _mode_functions(coordinates_f[:, 0], omega_f[0], states_f[:, 0].max())
    second_f, _ = _mode_functions(coordinates_f[:, 1], omega_f[1], states_f[:, 1].max())
    psi_f = first_f[states_f[:, 0]] * second_f[states_f[:, 1]]
    first_i, second_i = states_i.T
    d1, d2 = channel.derivative_couplings_au
    inserted_psi = -(d1 * derivative_first[first_i] * second[second_i]
                     + d2 * first[first_i] * derivative_second[second_i])
    amplitude = (inserted_psi * quadrature_weights) @ psi_f.T
    gap = channel.electronic_gap_hartree + (omega_f.sum() - omega_i.sum()) / 2
    mismatch = gap - (states_i @ omega_i)[:, None] + (states_f @ omega_f)[None, :]
    return np.sum(weights[:, None] * abs(amplitude)**2 * _rate_factor(mismatch, width))


def _mixed_channel():
    theta = 0.43
    return ICChannel(
        [0.0061, 0.0093], [0.0073, 0.0104], electronic_gap_hartree=-0.0175,
        derivative_couplings_au=np.array([3 - 1j, -2 + 2j]) * 1e-5,
        rotation=[[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], shift_au=[4.1, -3.4],
    )


class PreparedICTests(unittest.TestCase):
    def test_tilted_high_gap_matches_displaced_poisson_strengths(self):
        omega = 360 / _CM_PER_HARTREE
        alpha = np.sqrt(0.6)
        derivative = 0.002
        width = 30
        n = np.arange(100)
        poisson = np.exp(-alpha**2 + 2 * n * np.log(alpha) - [lgamma(int(level) + 1) for level in n])
        # Duschinsky J=1 and equal curvature. The excited accepting-mode
        # overlap of the initial one-quantum insertion is the Poisson
        # amplitude times n/alpha - alpha.
        strength = poisson * (n / alpha - alpha)**2 * (derivative**2 * omega / 2)
        for resonant_level in (18, 32):
            with self.subTest(resonant_level=resonant_level):
                channel = ICChannel(
                    [omega], [omega], electronic_gap_hartree=-resonant_level * omega,
                    derivative_couplings_au=[derivative], shift_au=[alpha * np.sqrt(2 / omega)],
                )
                expected = strength @ _rate_factor((n - resonant_level) * omega, width)
                result = run_prepared_ic(channel, broadening=ICBroadening("gaussian", width))
                self.assertTrue(result.converged)
                diagnostics = result.diagnostics
                self.assertGreater(diagnostics["gaussian_tilt_inverse_cm"], 0)
                self.assertGreater(diagnostics["untilted_convergence_error_s_inverse"], expected)
                self.assertGreater(diagnostics["tilted_sampling_alias_bound_s_inverse"], 0)
                self.assertLess(abs(result.rate_s_inverse - expected), diagnostics["convergence_error_s_inverse"])
                np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=2e-10, atol=0)

    def test_tilted_selected_mixture_matches_rotated_coordinate_integrals(self):
        channel = replace(_mixed_channel(), electronic_gap_hartree=-0.104)
        preparation = ICPreparation(initial_quanta=[[0, 0], [1, 0]], weights=[0.35, 0.65])
        broadening = ICBroadening("gaussian", 260)
        options = dict(preparation=preparation, broadening=broadening, convergence_rtol=3e-7)
        expected = _quadrature_rate(
            channel, preparation.initial_quanta, preparation.weights, broadening.width_cm_inverse,
            final_cutoff=29, quadrature_order=100,
        )
        result = run_prepared_ic(channel, **options)
        self.assertTrue(result.converged)
        self.assertGreater(result.diagnostics["gaussian_tilt_inverse_cm"], 0)
        self.assertLess(abs(result.rate_s_inverse - expected), result.diagnostics["convergence_error_s_inverse"])
        np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=2e-8, atol=0)
        phase = np.exp(0.31j)
        phased = run_prepared_ic(replace(channel, derivative_couplings_au=phase * channel.derivative_couplings_au), **options)
        self.assertTrue(phased.converged)
        np.testing.assert_allclose(phased.rate_s_inverse, result.rate_s_inverse, rtol=2e-10, atol=0)

    def test_unqualified_tilt_retains_original_diagnostics(self):
        channel = ICChannel(
            [0.01], [0.0003], electronic_gap_hartree=-0.025, derivative_couplings_au=[1e-5], shift_au=[0.7],
        )
        options = dict(broadening=ICBroadening("gaussian", 250), convergence_rtol=1e-16)
        with patch("pyscf_esd.ic_correlation._tilted_ic_rate", return_value=None):
            original = run_prepared_ic(channel, **options)
        result = run_prepared_ic(channel, **options)
        self.assertFalse(original.converged or result.converged)
        self.assertEqual(result.rate_s_inverse, original.rate_s_inverse)
        self.assertEqual(result.diagnostics, original.diagnostics)

    def test_displaced_n1_destructive_interference_and_sign(self):
        omega, coupling, width = 0.009, 2e-5, 120
        channel = ICChannel([omega], [omega], electronic_gap_hartree=omega, derivative_couplings_au=[coupling])
        options = dict(preparation=ICPreparation(initial_quanta=[1]), broadening=ICBroadening("gaussian", width),
                       final_max_quanta=25, convergence_atol_s_inverse=1.0)
        dark_shift = np.sqrt(2 / omega)
        bright = omega * coupling**2 / 2 * _rate_factor(0.0, width)
        for method in ("explicit", "correlation"):
            for shift in (0, dark_shift / 2, dark_shift):
                with self.subTest(method=method, shift=shift):
                    displaced = replace(channel, shift_au=[shift])
                    alpha = shift * np.sqrt(omega)
                    # <0_f|∂_Q|1_i> follows from the Gaussian integral of
                    # (1 - omega*Q^2), with mean -shift/2 and variance 1/(2*omega).
                    expected = bright * (1 - alpha**2 / 2)**2 * np.exp(-alpha**2 / 2)
                    result = run_prepared_ic(displaced, method=method, **options)
                    self.assertTrue(result.converged)
                    np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=1e-10, atol=1e-11 * bright)
                    np.testing.assert_allclose(result.diagnostics["integrated_strength_hartree2"],
                                               1.5 * coupling**2 * omega, rtol=1e-12, atol=0)

    def test_rotated_surfaces_agree_with_coordinate_derivatives(self):
        channel = _mixed_channel()
        width = 280.0
        explicit_options = dict(initial_max_quanta=9, final_max_quanta=16, max_overlaps=100_000)
        temperature = 700
        thermal_states = _states(9)
        beta_omega = channel.initial_frequencies_hartree / (_KB_HARTREE_PER_K * temperature)
        thermal_weights = (-np.expm1(-beta_omega)).prod() * np.exp(-(thermal_states @ beta_omega))
        selected_states = np.array([[1, 1], [2, 0], [0, 0]])
        selected_weights = np.array([0.3, 0.5, 0.2])
        for preparation, states, weights in (
            (ICPreparation(initial_quanta=selected_states, weights=selected_weights), selected_states, selected_weights),
            (ICPreparation(temperature_kelvin=temperature), thermal_states, thermal_weights),
        ):
            reference = _quadrature_rate(channel, states, weights, width)
            for method in ("explicit", "correlation"):
                with self.subTest(method=method, preparation=preparation):
                    result = run_prepared_ic(channel, preparation=preparation, broadening=ICBroadening("gaussian", width),
                                             method=method, **explicit_options)
                    self.assertTrue(result.converged)
                    np.testing.assert_allclose(result.rate_s_inverse, reference, rtol=2e-8, atol=0)

    def test_coherent_mode_sum_and_basis_gauge(self):
        channel = _mixed_channel()
        prep = ICPreparation(initial_quanta=[1, 1])
        options = dict(preparation=prep, broadening=ICBroadening("gaussian", 250), final_max_quanta=16)
        sign_i = np.array([-1, 1])
        sign_f = np.array([1, -1])
        transformed = replace(channel, rotation=sign_f[:, None] * channel.rotation * sign_i,
                              shift_au=channel.shift_au * sign_f,
                              derivative_couplings_au=channel.derivative_couplings_au * sign_i * np.exp(0.7j))
        for method in ("explicit", "correlation"):
            with self.subTest(method=method):
                before = run_prepared_ic(channel, method=method, **options)
                after = run_prepared_ic(transformed, method=method, **options)
                isolated_rate = sum(run_prepared_ic(
                    replace(channel, derivative_couplings_au=channel.derivative_couplings_au * mask),
                    method=method, **options,
                ).rate_s_inverse for mask in ([1, 0], [0, 1]))
                self.assertTrue(before.converged and after.converged)
                np.testing.assert_allclose(after.rate_s_inverse, before.rate_s_inverse, rtol=1e-12, atol=0)
                self.assertGreater(abs(isolated_rate - before.rate_s_inverse), before.rate_s_inverse * 0.03)

    def test_finite_temperature_one_quantum_sidebands(self):
        omega, coupling, temperature, width = 0.008, -1e-5, 1550, 180
        occupation = 1 / np.expm1(omega / (_KB_HARTREE_PER_K * temperature))
        for sign, kernel, method in product((-1, 1), ("gaussian", "lorentzian"), ("explicit", "correlation")):
            with self.subTest(direction=sign, kernel=kernel, method=method):
                gap = sign * omega
                channel = ICChannel([omega], [omega], electronic_gap_hartree=gap, derivative_couplings_au=[coupling])
                result = run_prepared_ic(channel, preparation=ICPreparation(temperature_kelvin=temperature),
                                         broadening=ICBroadening(kernel, width), method=method,
                                         initial_max_quanta=25, final_max_quanta=26)
                expected = coupling**2 * omega / 2 * (
                    (occupation + 1) * _rate_factor(gap + omega, width, kernel)
                    + occupation * _rate_factor(gap - omega, width, kernel)
                )
                self.assertTrue(result.converged)
                np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=2e-9, atol=0)
                np.testing.assert_allclose(result.diagnostics["integrated_strength_hartree2"],
                                           coupling**2 * omega * (occupation + 0.5), rtol=2e-9, atol=0)

    def test_v0_operator_equals_omega_weighted_coordinate(self):
        channel = _mixed_channel()
        affine = ISCChannel(
            channel.initial_frequencies_hartree, channel.final_frequencies_hartree,
            electronic_gap_hartree=channel.electronic_gap_hartree, rotation=channel.rotation, shift_au=channel.shift_au,
            soc_hartree=[0.0], spin_basis=("test",),
            soc_derivatives=(channel.initial_frequencies_hartree * channel.derivative_couplings_au)[:, None],
        )
        for method in ("explicit", "correlation"):
            rate_ic = run_prepared_ic(channel, broadening=ICBroadening("gaussian", 260), method=method, final_max_quanta=16)
            rate_q = run_prepared_isc(affine, broadening=ISCBroadening("gaussian", 260), method=method, final_max_quanta=16)
            np.testing.assert_allclose(rate_ic.rate_s_inverse, rate_q.total_rate_s_inverse, rtol=1e-12, atol=0)

    def test_projection_of_supplied_cartesian_nac(self):
        try:
            from pyscf import gto
            from pyscf.data.nist import AMU2AU
        except ImportError:
            self.skipTest("PySCF absent")
        mol_i = gto.M(atom="H 0 0 0; F 0 0 1.7", unit="bohr", basis="sto-3g", verbose=0)
        mol_f = gto.M(atom="H 0 0 0; F 0 1.8 0", unit="bohr", basis="sto-3g", verbose=0)
        stretch_i, stretch_f = np.zeros((2, 3)), np.zeros((2, 3))
        stretch_i[:, 2] = [-1, 1]
        stretch_f[:, 1] = [-1, 1]
        hessian_i, hessian_f = (0.2 * np.einsum("ax,by->abxy", stretch, stretch) for stretch in (stretch_i, stretch_f))
        normal_projection = prepare_ic_channel(
            mol_i, mol_f, hessian_i, hessian_f, cartesian_derivative_couplings_per_bohr=stretch_i * (0.3 + 0.4j),
            initial_gradient=np.zeros((2, 3)), final_gradient=np.zeros((2, 3)),
            initial_energy_hartree=-9.9, final_energy_hartree=-10.0,
        )
        expected = 0.5 * np.sqrt(np.sum(1 / (mol_i.atom_mass_list(isotope_avg=True) * AMU2AU)))
        np.testing.assert_allclose(abs(normal_projection.derivative_couplings_au[0]), expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(normal_projection.gap_00_hartree, -0.1, atol=1e-14, rtol=0)

    def test_numeric_archive_and_cli_convergence_status(self):
        channel = replace(_mixed_channel(), initial_state="A", final_state="B", source="synthetic reference")
        with TemporaryDirectory() as temporary:
            archive = Path(temporary) / "channel.npz"
            save_ic_channel(archive, channel)
            retained = load_ic_channel(archive)
            np.testing.assert_array_equal(retained.derivative_couplings_au, channel.derivative_couplings_au)
            np.testing.assert_array_equal(retained.rotation, channel.rotation)
            self.assertEqual(retained.source, channel.source)
            options = ["ic", str(archive), "--width", "270", "--level", "0,0", "--level", "1,0",
                       "--weight", "0.4", "--weight", "0.6"]
            with redirect_stdout(StringIO()) as stdout:
                self.assertEqual(main(options), 0)
            output = archive.with_suffix(".ic")
            payload = json.loads((output / "rates.json").read_text(encoding="utf-8"))
            expected = run_prepared_ic(channel, broadening=ICBroadening("gaussian", 270),
                                       preparation=ICPreparation(initial_quanta=[[0, 0], [1, 0]], weights=[0.4, 0.6]))
            self.assertEqual(payload["rate_s_inverse"], expected.rate_s_inverse)
            self.assertEqual(payload["status"], "complete")
            self.assertIn("A -> B", stdout.getvalue())
            partial = Path(temporary) / "cutoff.ic"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(options + ["--method", "explicit", "--final-max-quanta", "0", "--output", str(partial)]), 2)
            diagnostics = json.loads((partial / "rates.json").read_text(encoding="utf-8"))
            self.assertEqual(diagnostics["status"], "incomplete")
            self.assertGreater(diagnostics["diagnostics"]["omitted_rate_bound_s_inverse"], 0)


if __name__ == "__main__":
    unittest.main()
