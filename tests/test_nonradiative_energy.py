"""Independent state sums for prepared-channel vibrational energy corrections."""

import json
from math import lgamma

import numpy as np
import pytest

from pyscf_esd.anharmonic_energy import EnergyModeAssessment
from pyscf_esd.ic import ICBroadening, ICChannel, run_prepared_ic
from pyscf_esd.isc import ISCBroadening, ISCChannel, run_prepared_isc
from pyscf_esd.nonradiative_energy import run_energy_corrected_nonradiative


_CM_PER_HARTREE = 219474.6313632
_ATOMIC_TIME_S = 2.4188843265864e-17


def _line_rate(mismatch_hartree, width, strength):
    scaled = mismatch_hartree * _CM_PER_HARTREE / width
    kernel = np.exp(-scaled**2 / 2) / (width * np.sqrt(2 * np.pi))
    return 2 * np.pi * _CM_PER_HARTREE / _ATOMIC_TIME_S * strength * kernel


def _assessment(mode, frequency, *, shift=0., spacing=None, status="qualified"):
    return EnergyModeAssessment(
        mode=mode, harmonic_frequency_hartree=frequency, status=status,
        ground_shift_hartree=shift, effective_spacing_hartree=frequency if spacing is None else spacing,
        diagnostics={},
    )


@pytest.mark.parametrize("kind", ("ic", "isc"))
def test_mixed_complex_operators_match_the_existing_harmonic_solver(kind):
    angle = 0.43
    options = dict(
        electronic_gap_hartree=-0.0175,
        rotation=[[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        shift_au=[4.1, -3.4],
    )
    if kind == "ic":
        channel = ICChannel(
            [0.0061, 0.0093], [0.0073, 0.0104], **options,
            derivative_couplings_au=np.array([3 - 1j, -2 + 2j]) * 1e-5,
        )
        width = ICBroadening("gaussian", 150.)
        reference = run_prepared_ic(channel, broadening=width)
        expected = reference.rate_s_inverse
    else:
        channel = ISCChannel(
            [0.0061, 0.0093], [0.0073, 0.0104], **options,
            soc_hartree=np.array([3 - 1j, -2 + 2j]) * 1e-6,
            soc_derivatives=np.array([[2j, 1 - 1j], [2 + 1j, -2j]]) * 1e-7,
            expansion_origin="final", spin_basis=("x", "y"), spin_weights=[0.25, 0.75],
        )
        width = ISCBroadening("gaussian", 150.)
        reference = run_prepared_isc(channel, broadening=width)
        expected = reference.total_rate_s_inverse
    result = run_energy_corrected_nonradiative(channel, width)
    assert reference.converged and result.converged
    assert result.harmonic_rate_s_inverse == pytest.approx(expected, rel=2e-10)
    assert result.corrected_rate_s_inverse == result.harmonic_rate_s_inverse
    assert result.diagnostics["harmonic"]["status"] == "tilted_gaussian_trace"
    json.dumps(result.to_dict(), allow_nan=False)


def test_effective_spacing_changes_resonances_and_retains_displaced_oscillator_strengths():
    omega = 360. / _CM_PER_HARTREE
    alpha = np.sqrt(0.6)
    sigma = 30.
    channel = ISCChannel(
        [omega], [omega], electronic_gap_hartree=-omega * 32, soc_hartree=[0, 1e-5j, 0],
        shift_au=[alpha * np.sqrt(2 / omega)],
    )
    final_spacing = omega * 1.06
    initial_shift = omega * 0.15
    final_shift = omega * 0.04
    modes = np.arange(100)
    strengths = 1e-10 * np.exp(
        -alpha**2 + 2 * modes * np.log(alpha) - [lgamma(int(mode) + 1) for mode in modes],
    )
    expected_harmonic = _line_rate(channel.gap_00_hartree + modes * omega, sigma, strengths).sum()
    modified_gap = channel.gap_00_hartree + final_shift - initial_shift
    expected_corrected = _line_rate(modified_gap + modes * final_spacing, sigma, strengths).sum()
    result = run_energy_corrected_nonradiative(
        channel, ISCBroadening("gaussian", sigma),
        initial_corrections=(_assessment(0, omega, shift=initial_shift, spacing=omega * 2),),
        final_corrections=(_assessment(0, omega, shift=final_shift, spacing=final_spacing),),
    )
    assert result.converged
    assert abs(result.harmonic_rate_s_inverse - expected_harmonic) <= result.harmonic_error_s_inverse
    assert abs(result.corrected_rate_s_inverse - expected_corrected) <= result.corrected_error_s_inverse
    assert result.harmonic_rate_s_inverse == pytest.approx(expected_harmonic, rel=2e-10, abs=0)
    assert result.corrected_rate_s_inverse == pytest.approx(expected_corrected, rel=2e-10, abs=0)
    assert result.diagnostics["corrected_gap_00_hartree"] == pytest.approx(modified_gap)
    assert result.diagnostics["electronic_gap_hartree"] == channel.electronic_gap_hartree
    assert result.diagnostics["corrected"]["tilt_inverse_cm"] > 0.


def test_corrected_degenerate_modes_keep_the_rotated_complex_sideband_strengths():
    omega = 0.006
    shift = 0.0003
    angles = [[0.6, -0.8], [0.8, 0.6]]
    couplings = np.array([1 + 2j, -2 + 3j]) * 1e-4
    channel = ICChannel(
        [omega, omega], [omega, omega], rotation=angles, electronic_gap_hartree=-omega,
        derivative_couplings_au=couplings, final_mode_labels=("a", "b"),
    )
    stretch = _assessment(0, omega, shift=shift, spacing=omega + 0.0006)
    weights = abs(np.asarray(angles) @ couplings)**2 * omega / 2
    expected = _line_rate(np.array([0.0009, 0.0003]), 100., weights).sum()
    result = run_energy_corrected_nonradiative(
        channel, ICBroadening("gaussian", 100.), final_corrections=[stretch], max_time_points=5,
    )
    assert result.converged and result.corrected_error_s_inverse == 0
    assert result.corrected_rate_s_inverse == pytest.approx(expected, rel=2e-10, abs=0)
    assert result.diagnostics["final_modes"][0]["label"] == "a"


def test_unqualified_modes_are_retained_and_threshold_is_independent_of_kernel_width():
    omega = 0.006
    channel = ISCChannel([omega], [omega], electronic_gap_hartree=0.0001, soc_hartree=[1e-4, 0, 0])
    width = ISCBroadening("gaussian", 500.)
    failed = EnergyModeAssessment(0, omega, "geometry_distortion", None, None, {})
    broadened = run_energy_corrected_nonradiative(channel, width, initial_corrections=[failed])
    prepared = run_prepared_isc(channel, broadening=width)
    assert broadened.converged and broadened.harmonic_rate_s_inverse > 0.
    assert broadened.harmonic_rate_s_inverse == pytest.approx(prepared.total_rate_s_inverse)
    assert broadened.corrected_rate_s_inverse == broadened.harmonic_rate_s_inverse

    closed = run_energy_corrected_nonradiative(channel, width, initial_corrections=[failed], exclude_uphill=True)
    assert closed.harmonic_rate_s_inverse == closed.corrected_rate_s_inverse == 0.
    assert closed.converged and closed.diagnostics["corrected"]["status"] == "closed_0_0"
    assert closed.diagnostics["initial_modes"] == [
        {"mode": 0, "label": "1", "status": "geometry_distortion", "applied": False},
    ]
    opened = run_energy_corrected_nonradiative(
        channel, width, initial_corrections=[_assessment(0, omega, shift=0.0003)], exclude_uphill=True,
    )
    assert opened.converged and opened.harmonic_rate_s_inverse == 0.
    assert opened.corrected_rate_s_inverse == pytest.approx(_line_rate(-0.0002, 500., 1e-8))


def test_preserve_the_exact_zero_mode_origin_and_validate_mismatched_assessments():
    constant = np.array([1 + 2j, 0, 0]) * 1e-5
    channel = ISCChannel([], [], electronic_gap_hartree=-0.0001, soc_hartree=constant)
    width = ISCBroadening("gaussian", 500.)
    result = run_energy_corrected_nonradiative(channel, width)
    assert result.converged
    assert result.corrected_rate_s_inverse == pytest.approx(_line_rate(-0.0001, 500., np.vdot(constant, constant).real))
    far_detuned = ISCChannel([], [], electronic_gap_hartree=-1., soc_hartree=constant)
    underflow = run_energy_corrected_nonradiative(far_detuned, width)
    assert not underflow.converged
    assert underflow.diagnostics["corrected"]["status"] == "numerical_underflow_bound"
    assert underflow.corrected_rate_s_inverse == 0. < underflow.corrected_error_s_inverse

    omega = 0.006
    channel = ICChannel([omega], [omega], electronic_gap_hartree=-omega, derivative_couplings_au=[0.])
    width = ICBroadening("gaussian", 100.)
    correction = _assessment(0, omega)
    zero = run_energy_corrected_nonradiative(channel, width)
    assert zero.converged and zero.corrected_rate_s_inverse == zero.corrected_error_s_inverse == 0.
    with pytest.raises(ValueError, match="correction frequency"):
        run_energy_corrected_nonradiative(channel, width, final_corrections=[_assessment(0, 1.1 * omega)])
    with pytest.raises(ValueError, match="unique valid indices"):
        run_energy_corrected_nonradiative(channel, width, initial_corrections=[correction, correction])
    with pytest.raises(ValueError, match="Gaussian"):
        run_energy_corrected_nonradiative(channel, ICBroadening("lorentzian", 100.))
