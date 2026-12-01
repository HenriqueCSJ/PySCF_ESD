"""Unit, normalization, and vibrational checks for prepared antenna transfer."""

from math import exp, factorial, pi, sqrt

import numpy as np
import pytest

from pyscf_esd.antenna_transfer import (
    HarmonicBroadening,
    HarmonicPreparation,
    TransferChannel,
    average_transfer_rates,
    golden_rule_transfer_rate,
    harmonic_fcwd,
    sampled_spectral_overlap,
    sum_transfer_rates,
)


_HBAR_EV_S = 6.582119569e-16
_HARTREE_EV = 27.211386245981
_HARTREE_CM_INVERSE = 219474.6313632


def test_golden_rule_units_and_coupling_phase():
    expected = (2 * pi / _HBAR_EV_S) * (5e-4)**2 * 3.
    assert golden_rule_transfer_rate(3e-4 - 4e-4j, 3.) == pytest.approx(expected, rel=1e-10)
    assert golden_rule_transfer_rate(-5e-4, 3.) == pytest.approx(expected, rel=1e-10)
    assert golden_rule_transfer_rate(0., 3.) == 0.
    assert golden_rule_transfer_rate(5e-4, 0.) == 0.
    with pytest.raises(ValueError, match="nonnegative"):
        golden_rule_transfer_rate(1e-4, -1.)
    with pytest.raises(ValueError, match="finite"):
        golden_rule_transfer_rate(complex(1., float("inf")), 1.)


def test_overlap_is_exact_for_profile_slopes_on_different_irregular_grids():
    donor_energy = np.array([0., .7, 1.4, 2.])
    acceptor_energy = np.array([1., 1.3, 2.3, 3.])
    # Normalized profiles E/2 on [0, 2] and (3-E)/2 on [1, 3].
    expected = 13 / 24
    assert sampled_spectral_overlap(
        donor_energy, donor_energy, acceptor_energy, 3. - acceptor_energy,
    ) == pytest.approx(expected)
    assert sampled_spectral_overlap(
        donor_energy, 1e250 * donor_energy, acceptor_energy, 1e-250 * (3. - acceptor_energy),
    ) == pytest.approx(expected)
    assert sampled_spectral_overlap(
        acceptor_energy, 3. - acceptor_energy, donor_energy, donor_energy,
    ) == pytest.approx(expected)
    assert sampled_spectral_overlap([0., 1.], [1., 1.], [1., 2.], [1., 2.]) == 0.
    with pytest.raises(ValueError, match="increasing"):
        sampled_spectral_overlap([0., 0.], [1., 1.], [0., 1.], [1., 1.])
    with pytest.raises(ValueError, match="positive area"):
        sampled_spectral_overlap([0., 1.], [1., 1.], [0., 1.], [0., 0.])


def test_resolved_acceptor_channels_sum_and_initial_donor_channels_are_weighted():
    channels = [
        TransferChannel("D1", "A1", 1e-4, 2., .16),
        TransferChannel("D1", "A2", 1e-4j, .5, -.02),
        TransferChannel("D2", "A1", 2e-4, 1.5, .08),
    ]
    reference = (2 * pi / _HBAR_EV_S) * 1e-8
    assert sum_transfer_rates(channels[:2]) == pytest.approx(2.5 * reference, rel=1e-10)
    assert average_transfer_rates(channels, {"D1": .25, "D2": .75}) == pytest.approx(
        (.25 * 2.5 + .75 * 6.) * reference, rel=1e-10,
    )
    assert channels[1].gap_ev == -.02
    with pytest.raises(ValueError, match="duplicate"):
        sum_transfer_rates([channels[0], channels[0]])
    with pytest.raises(ValueError, match="single donor"):
        sum_transfer_rates(channels)
    with pytest.raises(ValueError, match="each channel donor"):
        average_transfer_rates(channels, {"D1": 1.})
    with pytest.raises(ValueError, match="sum to one"):
        average_transfer_rates(channels, {"D1": .2, "D2": .5})


@pytest.mark.parametrize(
    "frequencies, preparation",
    [([], HarmonicPreparation()), ([.005], HarmonicPreparation(initial_quanta=[3]))],
)
def test_unchanged_harmonic_surfaces_reduce_to_the_normalized_resonance_kernel(frequencies, preparation):
    width = 150.
    gap = .011
    result = harmonic_fcwd(
        frequencies, frequencies, gap_ev=gap, broadening=HarmonicBroadening("gaussian", width),
        preparation=preparation,
    )
    cm_per_ev = _HARTREE_CM_INVERSE / _HARTREE_EV
    expected = cm_per_ev * exp(-.5 * (cm_per_ev * gap / width)**2) / (sqrt(2 * pi) * width)
    assert result.fcwd_ev_inverse == pytest.approx(expected, rel=1e-12)
    assert result.error_ev_inverse == 0.
    assert result.gap_ev == result.gap_00_ev == gap
    assert result.diagnostics["harmonic_solver"]["accepting_state_window"] == "exact origin and sidebands"


def test_displaced_mode_matches_poisson_line_strengths_in_either_gap_direction():
    omega = .006
    strength = .25
    width = 200.
    quantum_ev = omega * _HARTREE_EV
    cm_per_ev = _HARTREE_CM_INVERSE / _HARTREE_EV
    options = {
        "broadening": HarmonicBroadening("lorentzian", width),
        "shift_au": [sqrt(2 * strength / omega)],
    }
    for gap in (quantum_ev, -quantum_ev):
        expected = sum(
            (exp(-strength) * strength**level / factorial(level)) * cm_per_ev / (
                pi * width * (1. + ((level * quantum_ev - gap) * cm_per_ev / width)**2)
            )
            for level in range(20)
        )
        result = harmonic_fcwd(
            [omega], [omega], gap_ev=gap, method="explicit", final_max_quanta=9, **options,
        )
        assert result.fcwd_ev_inverse == pytest.approx(expected, rel=1e-10)
        assert result.fcwd_ev_inverse > result.error_ev_inverse
        correlation = harmonic_fcwd([omega], [omega], gap_ev=gap, **options)
        assert abs(correlation.fcwd_ev_inverse - expected) < correlation.error_ev_inverse
    with pytest.raises(ValueError, match="was not resolved"):
        harmonic_fcwd([omega], [omega], gap_ev=quantum_ev, method="explicit", final_max_quanta=0, **options)


def test_harmonic_gap_uses_donor_minus_acceptor_zero_point_correction():
    result = harmonic_fcwd([.008], [.009], gap_ev=.010, broadening=HarmonicBroadening("lorentzian", 150.),
                           method="explicit", final_max_quanta=8)
    assert result.gap_00_ev == pytest.approx(.010 + .5 * (.008 - .009) * _HARTREE_EV)
