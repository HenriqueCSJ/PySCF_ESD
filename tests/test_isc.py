"""Independent analytic and coordinate-space checks for the prepared ISC rate."""

from itertools import product
from math import factorial
import unittest

import numpy as np
from numpy.polynomial.hermite import hermval
from numpy.polynomial.legendre import leggauss

from pyscf_esd.isc import ISCChannel, ISCPreparation, ISCBroadening, run_prepared_isc


ATOMIC_TIME_S = 2.4188843265864e-17
WAVENUMBER_PER_HARTREE = 219474.6313632
BOLTZMANN_HARTREE_PER_K = 3.166811563e-6
GOLDEN_RULE_PER_SECOND = 2 * np.pi / ATOMIC_TIME_S
METHODS = ("explicit", "correlation")


def _kernel_cm(mismatch_cm, width_cm, kind):
    scaled = np.asarray(mismatch_cm) / width_cm
    if kind == "gaussian":
        return np.exp(-0.5 * scaled**2) / (np.sqrt(2 * np.pi) * width_cm)
    return 1 / (np.pi * width_cm * (1 + scaled**2))


def _line_rate(mismatch_hartree, width_cm, strength, *, kind="gaussian"):
    density_per_cm = _kernel_cm(mismatch_hartree * WAVENUMBER_PER_HARTREE, width_cm, kind)
    return GOLDEN_RULE_PER_SECOND * WAVENUMBER_PER_HARTREE * density_per_cm * strength


def _breakdown(result):
    return np.array([
        result.constant_rate_s_inverse,
        result.linear_rate_s_inverse,
        result.interference_rate_s_inverse,
        result.rate_s_inverse,
    ])


def _states(modes, cutoff):
    # Generate by total occupation independently of the production recurrence.
    return np.array([state for state in product(range(cutoff + 1), repeat=modes) if sum(state) <= cutoff])


def _vibrational_functions(coordinates, frequencies, states):
    """Evaluate products of normalized Hermite functions on a coordinate grid."""
    lengths = coordinates * np.sqrt(frequencies)
    functions = np.ones((len(states), len(coordinates)))
    for mode, omega in enumerate(frequencies):
        x = lengths[:, mode]
        ground = (omega / np.pi)**0.25 * np.exp(-x**2 / 2)
        basis = np.array([
            ground * hermval(x, [0] * quantum + [1]) / np.sqrt(float(2**quantum * factorial(quantum)))
            for quantum in range(states[:, mode].max() + 1)
        ])
        functions *= basis[states[:, mode]]
    return functions


def _coordinate_reference(omega_i, omega_f, rotation, shift, c, slopes, states_i, states_f,
                          populations, electronic_gap, width_cm, *, kind="gaussian", origin="initial", nodes=88):
    """Gauss–Legendre integration in physical coordinates, followed by the state sum."""
    points, weights = leggauss(nodes)
    half_range = 11.0 / np.sqrt(min(omega_i.min(), omega_f.min())) + np.linalg.norm(shift)
    axis = points * half_range
    weights *= half_range
    coordinates = np.column_stack([grid.ravel() for grid in np.meshgrid(axis, axis, indexing="ij")])
    product_weights = np.outer(weights, weights).ravel()
    psi_i = _vibrational_functions(coordinates, omega_i, states_i)
    final_coordinates = coordinates @ rotation.T + shift
    psi_f = _vibrational_functions(final_coordinates, omega_f, states_f)
    weighted_psi_i = psi_i * product_weights
    overlap = weighted_psi_i @ psi_f.T
    constant = overlap[:, :, None] * c
    expansion_coordinates = coordinates if origin == "initial" else final_coordinates
    moment = np.stack([(weighted_psi_i * coordinate) @ psi_f.T for coordinate in expansion_coordinates.T], axis=-1)
    linear = moment @ slopes
    # The input gap is E_final,el - E_initial,el between the electronic minima.
    # The independent state sum adds the signed zero-point difference once.
    zpe_gap = (omega_f.sum() - omega_i.sum()) / 2
    mismatches = electronic_gap + zpe_gap + (states_f @ omega_f)[None, :] - (states_i @ omega_i)[:, None]
    resonance_weights = populations[:, None] * _line_rate(mismatches, width_cm, 1.0, kind=kind)
    components = np.array([
        abs(constant)**2,
        abs(linear)**2,
        2 * (constant.conj() * linear).real,
        abs(constant + linear)**2,
    ])
    return np.einsum("cifs,if->cs", components, resonance_weights)


def _mixed_surfaces():
    theta = 0.47
    return (
        np.array([0.0060, 0.0105]),
        np.array([0.0072, 0.0091]),
        np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]),
        np.array([4.2, -3.3]),
        np.array([4 + 2j, -1 + 3j, 1 - 1j]) * 1e-6,
        np.array([[2 - 3j, 5 + 2j, -1j], [-3 + 2j, 1j, 4 - 2j]]) * 1e-7,
    )


def _channel(mixed, electronic_gap, **options):
    omega_i, omega_f, rotation, shift, c, slopes = mixed
    return ISCChannel(
        omega_i, omega_f, electronic_gap_hartree=electronic_gap, rotation=rotation,
        shift_au=shift, soc_hartree=c, soc_derivatives=slopes, **options,
    )


def _check_constant_soc_rate(method, kind, detuning_in_widths):
    omega = 0.008
    width_cm = 85.0
    mismatch = detuning_in_widths * width_cm / WAVENUMBER_PER_HARTREE
    soc = np.array([5 - 3j, -2j, 0]) * 1e-6
    channel = ISCChannel([omega], [omega], electronic_gap_hartree=mismatch, soc_hartree=soc)
    result = run_prepared_isc(
        channel, preparation=ISCPreparation(), broadening=ISCBroadening(kind=kind, width_cm_inverse=width_cm),
        method=method, final_max_quanta=3,
    )
    expected = _line_rate(mismatch, width_cm, abs(soc)**2, kind=kind)
    np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=1e-6, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.constant_rate_s_inverse, expected, rtol=1e-6, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.linear_rate_s_inverse, 0, rtol=0, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.interference_rate_s_inverse, 0, rtol=0, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.total_rate_s_inverse, expected.sum(), rtol=1e-6, atol=0)


def _check_zero_soc(method, mixed_surfaces):
    omega_i, omega_f, rotation, shift, c, slopes = mixed_surfaces
    channel = _channel((omega_i, omega_f, rotation, shift, np.zeros_like(c), np.zeros_like(slopes)), -0.013)
    result = run_prepared_isc(
        channel, preparation=ISCPreparation(temperature_kelvin=520),
        broadening=ISCBroadening(kind="gaussian", width_cm_inverse=120.0), method=method,
        initial_max_quanta=4, final_max_quanta=7,
    )
    np.testing.assert_array_equal(_breakdown(result), 0)
    assert result.total_rate_s_inverse == 0


def _check_promoting_mode_ladder_strengths(method, detuning_sign):
    omega, width_cm = 0.0075, 130.0
    slope = np.array([2 + 1j, 1 - 3j, 0]) * 1e-7
    quantum = 3
    mismatch = detuning_sign * 0.37 * width_cm / WAVENUMBER_PER_HARTREE
    gap = detuning_sign * omega + mismatch
    channel = ISCChannel([omega], [omega], electronic_gap_hartree=gap, soc_hartree=[0, 0, 0],
                         soc_derivatives=[slope])
    result = run_prepared_isc(
        channel, preparation=ISCPreparation(initial_quanta=((quantum,),), weights=(1.0,)),
        broadening=ISCBroadening(kind="gaussian", width_cm_inverse=width_cm), method=method, final_max_quanta=5,
    )
    unit_strength = abs(slope)**2 / (2 * omega)
    expected = (_line_rate(gap + omega, width_cm, (quantum + 1) * unit_strength)
                + _line_rate(gap - omega, width_cm, quantum * unit_strength))
    np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=1e-6, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.linear_rate_s_inverse, expected, rtol=1e-6, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.constant_rate_s_inverse, 0, rtol=0, atol=expected.max() * 1e-8)
    np.testing.assert_allclose(result.interference_rate_s_inverse, 0, rtol=0, atol=expected.max() * 1e-8)


def _check_displaced_oscillator_and_signed_zpe(method):
    omega, huang_rhys = 0.0068, 0.63
    width_cm, target = 105.0, 2
    gap = -target * omega + 0.45 * width_cm / WAVENUMBER_PER_HARTREE
    c = np.array([1 - 2j, 1j, 0]) * 1e-6
    channel = ISCChannel([omega], [omega], electronic_gap_hartree=gap, soc_hartree=c,
                         shift_au=[np.sqrt(2 * huang_rhys / omega)])
    broadening = ISCBroadening(kind="gaussian", width_cm_inverse=width_cm)
    result = run_prepared_isc(channel, preparation=ISCPreparation(), broadening=broadening,
                              method=method, final_max_quanta=12)
    weights = np.array([np.exp(-huang_rhys) * huang_rhys**n / factorial(n) for n in range(20)])
    expected = _line_rate(gap + np.arange(20) * omega, width_cm, weights).sum() * abs(c)**2
    np.testing.assert_allclose(result.rate_s_inverse, expected, rtol=1e-6, atol=expected.max() * 1e-8)

    omega_f = 1.36 * omega
    zpe_compensating_gap = (omega - omega_f) / 2
    unequal = ISCChannel([omega], [omega_f], electronic_gap_hartree=zpe_compensating_gap, soc_hartree=c)
    zpe_result = run_prepared_isc(unequal, preparation=ISCPreparation(), broadening=broadening,
                                 method=method, final_max_quanta=8)
    # At resonance of the 0–0 line, squeezed even excitations are outside the Gaussian.
    overlap_squared = 2 * np.sqrt(omega * omega_f) / (omega + omega_f)
    expected = _line_rate(0, width_cm, abs(c)**2 * overlap_squared)
    np.testing.assert_allclose(zpe_result.rate_s_inverse, expected, rtol=1e-6, atol=expected.max() * 1e-8)


def _check_dark_resonance(method):
    omega, shift, width_cm = 0.009, 5.6, 105.0
    slopes = np.array([3 + 4j, 3 + 4j, 0]) * 1e-7
    c = (shift / 2) * slopes * [1, -1, 0]
    channel = ISCChannel([omega], [omega], electronic_gap_hartree=0.0, soc_hartree=c,
                         soc_derivatives=[slopes], shift_au=[shift])
    result = run_prepared_isc(
        channel, preparation=ISCPreparation(), broadening=ISCBroadening(kind="gaussian", width_cm_inverse=width_cm),
        method=method, final_max_quanta=10,
    )
    ground_overlap_squared = np.exp(-omega * shift**2 / 2)
    expected = _line_rate(0, width_cm, ground_overlap_squared * abs(c[0])**2)
    expected_components = expected * np.array([[1, 1, 0], [1, 1, 0], [-2, 2, 0], [0, 4, 0]])
    # The ground line is exactly dark in the first sublevel; the Gaussian
    # contributions from the other lines are below this absolute threshold.
    np.testing.assert_allclose(_breakdown(result), expected_components, rtol=1e-6, atol=4 * expected * 1e-8)


def _mixed_rate_control(preparation_kind, mixed_surfaces, kind="gaussian"):
    omega_i, omega_f, *_ = mixed_surfaces
    electronic_gap, width_cm = -0.00695, 175.0
    initial_cutoff, final_cutoff = 8, 16
    if preparation_kind == "thermal":
        temperature = 680.0
        preparation = ISCPreparation(temperature_kelvin=temperature)
        states_i = _states(2, initial_cutoff)
        kbt = BOLTZMANN_HARTREE_PER_K * temperature
        inverse_partition = np.prod(1 - np.exp(-omega_i / kbt))
        populations = np.exp(-(states_i @ omega_i) / kbt) * inverse_partition
    else:
        states_i = np.array([(1, 0), (0, 2)])
        populations = np.array([0.42, 0.58])
        preparation = ISCPreparation(initial_quanta=tuple(map(tuple, states_i)), weights=tuple(populations))
    states_f = _states(len(omega_f), final_cutoff)
    args = (*mixed_surfaces, states_i, states_f, populations, electronic_gap, width_cm)
    reference = _coordinate_reference(*args, kind=kind)
    refined = _coordinate_reference(*args, kind=kind, nodes=100)
    np.testing.assert_allclose(refined, reference, rtol=5e-9, atol=1e-10 * abs(refined).max())
    broadening = ISCBroadening(kind=kind, width_cm_inverse=width_cm)
    options = dict(preparation=preparation, broadening=broadening, initial_max_quanta=initial_cutoff,
                   final_max_quanta=final_cutoff)
    return electronic_gap, options, refined


def _check_mixed_rates_against_quadrature(preparation_kind, mixed_surfaces, kind):
    gap, options, expected = _mixed_rate_control(preparation_kind, mixed_surfaces, kind)
    channel = _channel(mixed_surfaces, gap)
    bright_control = expected[-1].max()
    actual_components = []
    for method in METHODS:
        result = run_prepared_isc(channel, method=method, **options)
        actual_components.append(_breakdown(result))
        np.testing.assert_allclose(_breakdown(result), expected, rtol=1e-5, atol=bright_control * 1e-8)
        np.testing.assert_allclose(result.total_rate_s_inverse, expected[-1].sum(), rtol=1e-5, atol=0)
    np.testing.assert_allclose(*actual_components, rtol=1e-5, atol=bright_control * 1e-8)
    assert np.any(expected[2] > bright_control * 1e-3)
    assert np.any(expected[2] < -bright_control * 1e-3)


def _check_coordinate_and_spin_gauges(method, mixed_surfaces):
    omega_i, omega_f, rotation, shift, c, slopes = mixed_surfaces
    gap = -0.00695
    number_state = (1, 1)
    options = dict(preparation=ISCPreparation(initial_quanta=(number_state,)),
                   broadening=ISCBroadening(kind="gaussian", width_cm_inverse=175.0),
                   method=method, final_max_quanta=16)
    reference = run_prepared_isc(_channel(mixed_surfaces, gap), **options)
    expected = _breakdown(reference)
    bright_control = expected[-1].max()

    phase = np.exp(0.91j)
    initial_signs = np.diag([-1.0, 1.0])
    final_signs = np.diag([1.0, -1.0])
    regauged = (omega_i, omega_f, final_signs @ rotation @ initial_signs, final_signs @ shift,
                phase * c, phase * (initial_signs @ slopes))
    sign_and_phase = run_prepared_isc(_channel(regauged, gap), **options)

    slopes_f = rotation @ slopes
    coupling_f = c - shift @ slopes_f
    final_origin = (omega_i, omega_f, rotation, shift, coupling_f, slopes_f)
    moved_origin = run_prepared_isc(_channel(final_origin, gap, expansion_origin="final"), **options)
    np.testing.assert_allclose(_breakdown(sign_and_phase), expected, rtol=1e-6, atol=bright_control * 1e-8)
    np.testing.assert_allclose(moved_origin.rate_s_inverse, reference.rate_s_inverse,
                               rtol=1e-6, atol=bright_control * 1e-8)
    expected_final_origin = _coordinate_reference(
        *final_origin, np.array([number_state]), _states(2, 16), np.ones(1), gap, 175.0, origin="final",
    )
    np.testing.assert_allclose(_breakdown(moved_origin), expected_final_origin, rtol=1e-6, atol=bright_control * 1e-8)
    assert np.max(abs(expected_final_origin[:3] - expected[:3])) > bright_control * 1e-2

    unitary_mix = np.array([[1, 1j, 0], [1j, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    spin_rotated = (omega_i, omega_f, rotation, shift, c @ unitary_mix, slopes @ unitary_mix)
    rotated_result = run_prepared_isc(_channel(spin_rotated, gap), **options)
    np.testing.assert_allclose(_breakdown(rotated_result).sum(axis=1), expected.sum(axis=1),
                               rtol=1e-6, atol=bright_control * 1e-8)
    assert np.max(abs(rotated_result.rate_s_inverse - reference.rate_s_inverse)) > bright_control * 1e-2

    doubled = (omega_i, omega_f, rotation, shift, 2 * c, 2 * slopes)
    doubled_result = run_prepared_isc(_channel(doubled, gap), **options)
    np.testing.assert_allclose(_breakdown(doubled_result), 4 * expected, rtol=1e-6, atol=bright_control * 1e-8)

    isolated_mode_rates = np.zeros_like(reference.linear_rate_s_inverse)
    for mode in range(len(slopes)):
        single_mode = np.zeros_like(slopes)
        single_mode[mode] = slopes[mode]
        one_mode = (omega_i, omega_f, rotation, shift, np.zeros_like(c), single_mode)
        isolated_mode_rates += run_prepared_isc(_channel(one_mode, gap), **options).linear_rate_s_inverse
    assert np.max(abs(isolated_mode_rates - reference.linear_rate_s_inverse)) > bright_control * 1e-3


def _check_detailed_balance(method, widths_at_two_quanta):
    omega, temperature = 0.0034, 840.0
    slope = np.array([2 + 1j, 3j, 1 - 2j]) * 1e-7
    kbt = BOLTZMANN_HARTREE_PER_K * temperature
    mean_occupation = 1 / np.expm1(omega / kbt)
    forward = ISCChannel([omega], [omega], electronic_gap_hartree=-omega, soc_hartree=[0, 0, 0],
                         soc_derivatives=[slope])
    reverse = ISCChannel([omega], [omega], electronic_gap_hartree=omega, soc_hartree=[0, 0, 0],
                         soc_derivatives=[slope.conj()], initial_state="T1", final_state="S1",
                         spin_weights=(1 / 3, 1 / 3, 1 / 3))
    options = dict(preparation=ISCPreparation(temperature_kelvin=temperature), method=method,
                   initial_max_quanta=24, final_max_quanta=25)

    width_cm = 2 * omega * WAVENUMBER_PER_HARTREE / widths_at_two_quanta
    broadening = ISCBroadening(kind="gaussian", width_cm_inverse=width_cm)
    rate_forward = run_prepared_isc(forward, broadening=broadening, **options).total_rate_s_inverse
    # The reverse prepared triplet has equal initial occupation across its three sublevels.
    reverse_result = run_prepared_isc(reverse, broadening=broadening, **options)
    rate_reverse = reverse_result.total_rate_s_inverse
    np.testing.assert_allclose(reverse_result.invariant_rate_s_inverse, 3 * rate_reverse, rtol=1e-12, atol=0)
    off_resonance = np.exp(-widths_at_two_quanta**2 / 2)
    peak_rate = _line_rate(0, width_cm, np.sum(abs(slope)**2) / (2 * omega))
    expected_forward = peak_rate * (mean_occupation + 1 + off_resonance * mean_occupation)
    expected_reverse = peak_rate * (mean_occupation + off_resonance * (mean_occupation + 1)) / 3
    np.testing.assert_allclose(rate_forward, expected_forward, rtol=1e-6, atol=0)
    np.testing.assert_allclose(rate_reverse, expected_reverse, rtol=1e-6, atol=0)

    ratio = rate_forward / rate_reverse
    # Z_T / Z_S = 3 exp(omega/kBT), as the vibrational partition factors cancel.
    canonical_ratio = 3 * np.exp(omega / kbt)
    if widths_at_two_quanta > 10:
        np.testing.assert_allclose(ratio, canonical_ratio, rtol=1e-6, atol=0)
    else:
        assert ratio < 0.8 * canonical_ratio


def _check_final_state_cutoff():
    omega, width_cm, huang_rhys = 0.0070, 75.0, 1.2
    c = np.array([1 + 3j, 1.7j, 0]) * 1e-6
    gap = -2 * omega
    channel = ISCChannel([omega], [omega], electronic_gap_hartree=gap, soc_hartree=c,
                         shift_au=[np.sqrt(2 * huang_rhys / omega)])
    options = dict(preparation=ISCPreparation(), method="explicit",
                   broadening=ISCBroadening(kind="gaussian", width_cm_inverse=width_cm))
    coarse = run_prepared_isc(channel, final_max_quanta=1, **options)
    resolved = run_prepared_isc(channel, final_max_quanta=5, **options)
    refined = run_prepared_isc(channel, final_max_quanta=12, **options)
    peak_rate = _line_rate(0, width_cm, abs(c)**2)
    weights = np.array([np.exp(-huang_rhys) * huang_rhys**n / factorial(n) for n in range(24)])
    reference = np.sum(_line_rate(gap + np.arange(24) * omega, width_cm, weights)) * np.sum(abs(c)**2)
    assert coarse.total_rate_s_inverse < 1e-8 * reference
    np.testing.assert_allclose(resolved.total_rate_s_inverse, reference, rtol=1e-6, atol=0)
    np.testing.assert_allclose(refined.total_rate_s_inverse, reference, rtol=1e-6, atol=0)
    for cutoff, result in ((1, coarse), (5, resolved), (12, refined)):
        theoretical_bound = peak_rate * weights[cutoff + 1:].sum()
        reported_bound = np.asarray(result.diagnostics["omitted_rate_bound_s_inverse"])[-1]
        np.testing.assert_allclose(reported_bound, theoretical_bound, rtol=1e-7, atol=1e-12 * reference)
        assert abs(reference - result.total_rate_s_inverse) <= reported_bound.sum() + 1e-12 * reference
    assert not coarse.converged
    assert refined.converged


class PreparedISCTests(unittest.TestCase):
    def test_broadening_kernel_integrates_to_one_in_wavenumbers(self):
        nodes, weights = leggauss(96)
        width = 79.0
        gaussian = ISCBroadening(kind="gaussian", width_cm_inverse=width)
        lorentzian = ISCBroadening(kind="lorentzian", width_cm_inverse=width)

        # The tangent map integrates the Lorentzian over the whole real line.
        angle = np.pi * nodes / 2
        area_gaussian = (10 * width) * (weights @ gaussian.density_per_cm_inverse(10 * width * nodes))
        area_lorentzian = (np.pi * width / 2) * (
            weights @ (lorentzian.density_per_cm_inverse(width * np.tan(angle)) / np.cos(angle)**2)
        )
        np.testing.assert_allclose([area_gaussian, area_lorentzian], 1, rtol=0, atol=1e-12)

    def test_constant_soc_uses_normalized_density_for_both_signs_of_mismatch(self):
        for method, kind, detuning in product(METHODS, ("gaussian", "lorentzian"), (0.0, -1.25, 1.25)):
            with self.subTest(method=method, kind=kind, detuning_in_widths=detuning):
                _check_constant_soc_rate(method, kind, detuning)

    def test_zero_soc_on_displaced_mixed_surfaces(self):
        for method in METHODS:
            with self.subTest(method=method):
                _check_zero_soc(method, _mixed_surfaces())

    def test_selected_initial_state_obeys_single_promoting_mode_selection_rules(self):
        for method, detuning_sign in product(METHODS, (-1, 1)):
            with self.subTest(method=method, detuning_sign=detuning_sign):
                _check_promoting_mode_ladder_strengths(method, detuning_sign)

    def test_displaced_poisson_distribution_and_signed_zero_point_gap(self):
        for method in METHODS:
            with self.subTest(method=method):
                _check_displaced_oscillator_and_signed_zpe(method)

    def test_destructive_interference_makes_an_exactly_dark_resonance(self):
        for method in METHODS:
            with self.subTest(method=method):
                _check_dark_resonance(method)

    def test_mixed_mode_thermal_and_selected_rates_agree_with_coordinate_quadrature(self):
        for preparation, kernel in (("thermal", "gaussian"), ("selected", "gaussian"), ("selected", "lorentzian")):
            with self.subTest(preparation=preparation, kernel=kernel):
                _check_mixed_rates_against_quadrature(preparation, _mixed_surfaces(), kernel)

    def test_modal_signs_electronic_phase_spin_rotation_and_expansion_origin(self):
        for method in METHODS:
            with self.subTest(method=method):
                _check_coordinate_and_spin_gauges(method, _mixed_surfaces())

    def test_forward_reverse_detailed_balance_and_finite_smoothing(self):
        for method, widths_at_two_quanta in product(METHODS, (15.0, 1.6)):
            with self.subTest(method=method, widths_at_two_quanta=widths_at_two_quanta):
                _check_detailed_balance(method, widths_at_two_quanta)

    def test_final_state_cutoff_refinement_controls_resonant_density(self):
        _check_final_state_cutoff()

    def test_explicit_truncation_preserves_the_untruncated_boltzmann_partition(self):
        omega, width_cm, temperature = 0.004, 82.0, 860.0
        channel = ISCChannel([omega], [omega], electronic_gap_hartree=0.0, soc_hartree=[2e-6, 0, 0])
        options = dict(preparation=ISCPreparation(temperature_kelvin=temperature), method="explicit",
                       final_max_quanta=4, broadening=ISCBroadening(kind="gaussian", width_cm_inverse=width_cm))
        boltzmann_ratio = np.exp(-omega / (BOLTZMANN_HARTREE_PER_K * temperature))
        full_rate = _line_rate(0, width_cm, 4e-12)
        for cutoff in (0, 2, 4):
            with self.subTest(initial_cutoff=cutoff):
                result = run_prepared_isc(channel, initial_max_quanta=cutoff, **options)
                expected_coverage = 1 - boltzmann_ratio**(cutoff + 1)
                np.testing.assert_allclose(result.diagnostics["initial_population_coverage"], expected_coverage,
                                           rtol=1e-12, atol=0)
                np.testing.assert_allclose(result.total_rate_s_inverse, full_rate * expected_coverage,
                                           rtol=1e-6, atol=0)
                expected_bound = full_rate * (1 - expected_coverage)
                actual_bound = np.sum(result.diagnostics["omitted_rate_bound_s_inverse"][-1])
                np.testing.assert_allclose(actual_bound, expected_bound, rtol=1e-8, atol=0)

    def test_correlation_refinement_detects_a_short_time_window(self):
        omega, width_cm, huang_rhys = 0.007, 75.0, 1.2
        c = np.array([1 + 2j, 0.2j, 0]) * 1e-6
        gap = -2 * omega
        channel = ISCChannel([omega], [omega], electronic_gap_hartree=gap, soc_hartree=c,
                             shift_au=[np.sqrt(2 * huang_rhys / omega)])
        options = dict(method="correlation", broadening=ISCBroadening(kind="gaussian", width_cm_inverse=width_cm))
        period = 2 * np.pi / (omega * WAVENUMBER_PER_HARTREE)
        long_window = 7 / width_cm
        fine_step = period / 32
        short = run_prepared_isc(channel, time_step_inverse_cm=fine_step,
                                 time_window_inverse_cm=0.25 / width_cm, **options)
        refined = run_prepared_isc(channel, time_step_inverse_cm=fine_step,
                                   time_window_inverse_cm=long_window, **options)
        weights = np.array([np.exp(-huang_rhys) * huang_rhys**n / factorial(n) for n in range(24)])
        exact = _line_rate(gap + np.arange(24) * omega, width_cm, weights).sum() * abs(c)**2
        self.assertFalse(short.converged)
        self.assertTrue(refined.converged)
        self.assertGreater(max(short.diagnostics["window_doubling_change_s_inverse"][-1]), 0.005 * exact.max())
        self.assertGreater(max(short.diagnostics["analytic_time_tail_bound_s_inverse"][-1]), 0.005 * exact.max())
        np.testing.assert_allclose(refined.rate_s_inverse, exact, rtol=1e-6, atol=exact.max() * 1e-8)

    def test_commensurate_aliased_grids_cannot_qualify_an_inaccurate_resonance(self):
        omega, displacement, width = 0.005, 11.0, 20.0
        c = 1e-5
        channel = ISCChannel([omega], [omega], electronic_gap_hartree=-omega, soc_hartree=[c, 0, 0],
                             shift_au=[displacement])
        options = dict(method="correlation", broadening=ISCBroadening(kind="gaussian", width_cm_inverse=width))
        huang_rhys = omega * displacement**2 / 2
        expected = _line_rate(0, width, c**2 * huang_rhys * np.exp(-huang_rhys))
        safe = run_prepared_isc(channel, **options)
        self.assertTrue(safe.converged)
        np.testing.assert_allclose(safe.total_rate_s_inverse, expected, rtol=1e-6, atol=0)

        # Both the initial coarse time step and its half sample only multiples
        # of the oscillator period. Agreement on these two grids is insufficient.
        common_alias_step = 4 * np.pi / (omega * WAVENUMBER_PER_HARTREE)
        result = run_prepared_isc(channel, time_step_inverse_cm=common_alias_step, **options)
        self.assertFalse(result.diagnostics["sampling_guard_passed"])
        self.assertFalse(result.converged)


if __name__ == "__main__":
    unittest.main()
