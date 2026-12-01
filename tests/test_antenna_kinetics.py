"""Analytic checks for prepared first-order sensitization networks."""

import numpy as np
import pytest

from pyscf_esd.antenna_kinetics import AntennaKinetics, Transition


def test_stiff_cascade_resolves_ps_to_ms_and_counts_parallel_channels():
    model = AntennaKinetics(
        ["S", "T", "M"],
        [
            Transition("S", "T", 8e11, "isc"),
            Transition("S", None, 2e11, "loss"),
            Transition("T", "M", 6e6, "transfer"),
            Transition("T", "M", 1e6, "alternative_transfer"),
            Transition("T", None, 3e6, "loss"),
            Transition("M", None, 4e2, "radiative", "metal"),
            Transition("M", None, 6e2, "loss"),
        ],
    )
    np.testing.assert_array_equal(
        model.generator,
        [[-1e12, 0., 0.], [8e11, -1e7, 0.], [0., 7e6, -1e3]],
    )

    initial = {"S": 1.}
    times = np.array([1e-3, 0., 1e-13, 4e-8, 1e-5, 4e-12, 5e-4, 4e-8])

    def response(exponential):
        ligand, triplet, metal = [exponential(rate) for rate in (1e12, 1e7, 1e3)]
        return np.stack(
            [
                ligand,
                8e11 / (1e12 - 1e7) * (triplet - ligand),
                8e11 * 7e6 / (1e12 - 1e7) * (
                    (metal - triplet) / (1e7 - 1e3) - (metal - ligand) / (1e12 - 1e3)
                ),
            ],
            axis=-1,
        )

    observed = model.populations(times, initial)
    expected = response(lambda rate: np.exp(-rate * times))
    np.testing.assert_allclose(observed, expected, rtol=3e-8, atol=5e-12)
    assert np.all(observed >= 0.)
    assert np.all(observed.sum(axis=1) <= 1. + 1e-12)
    np.testing.assert_array_equal(observed[1], [1., 0., 0.])

    horizon = 1e-3
    expected_integral = response(lambda rate: -np.expm1(-rate * horizon) / rate)
    sources = [0, 0, 1, 1, 1, 2, 2]
    rates = [edge.rate_s for edge in model.transitions]
    np.testing.assert_allclose(
        model.integrated_events(initial, horizon),
        expected_integral[sources] * rates,
        rtol=3e-9,
    )
    np.testing.assert_allclose(
        model.integrated_events(initial), [.8, .2, .48, .08, .24, .224, .336],
    )
    assert model.first_hit_probability("M", initial) == pytest.approx(.56)
    assert model.photon_yield(initial, "metal") == pytest.approx(.224)
    assert model.photon_yield({"M": 1.}, "metal") == pytest.approx(.4)
    np.testing.assert_allclose(
        model.photoluminescence(times, initial, "metal", states=["M"]),
        400. * expected[:, 2],
        rtol=3e-8,
        atol=2e-9,
    )
    np.testing.assert_array_equal(model.photoluminescence(times, initial, states="S"), 0.)
    np.testing.assert_allclose(
        model.transient_absorption(times, initial, {"S": -1.3, "T": .5}),
        expected @ [-1.3, .5, 0.],
        rtol=3e-8,
        atol=5e-12,
    )


def test_first_hit_is_distinct_from_repeated_transfer_and_handles_initial_mixture():
    model = AntennaKinetics(
        ["D", "M"],
        [
            Transition("D", "M", 10., "transfer"),
            Transition("D", None, 2., "loss"),
            Transition("M", "D", 12., "back_transfer"),
            Transition("M", None, 3., "radiative", "metal"),
            Transition("M", None, 3., "loss"),
        ],
    )
    gross_entries = (10 / 12) / (1 - 10 / 12 * 12 / 18)
    assert model.integrated_events({"D": 1.})[0] == pytest.approx(gross_entries)
    assert gross_entries > 1.
    assert model.first_hit_probability("M", {"D": 1.}) == pytest.approx(10 / 12)
    assert model.first_hit_probability({"D", "M"}, {"D": 1.}) == 1.
    assert model.first_hit_probability("M", [.8, .2]) == pytest.approx(.2 + .8 * 10 / 12)
    assert model.photon_yield({"D": 1.}) == pytest.approx(gross_entries * 3 / 18)


def test_finite_first_hit_counts_initial_targets_and_stops_on_entry():
    model = AntennaKinetics(
        ["D", "M"],
        [
            Transition("D", "M", 10., "transfer"),
            Transition("D", None, 2., "loss"),
            Transition("M", "D", 12., "back_transfer"),
        ],
    )
    initial = {"D": .8, "M": .2}
    horizon = .1
    assert model.first_hit_probability("M", initial, 0.) == .2
    assert model.first_hit_probability("M", initial, horizon) == pytest.approx(
        .2 + .8 * 10 / 12 * -np.expm1(-12 * horizon), rel=3e-10,
    )


@pytest.mark.parametrize("horizon", (0., .1, None))
def test_competing_first_entries_exclude_recrossing_and_later_metal_cascades(horizon):
    model = AntennaKinetics(
        ["D", "C", "M1", "M2", "M3"],
        [
            Transition("D", "C", 11., "exchange"),
            Transition("C", "D", 13., "exchange"),
            Transition("D", "M1", 2., "transfer"),
            Transition("C", "M1", 2., "transfer"),
            Transition("D", "M2", 3., "transfer"),
            Transition("C", "M2", 3., "transfer"),
            Transition("D", None, 1., "loss"),
            Transition("C", None, 1., "loss"),
            Transition("M1", "M2", 100., "cascade"),
            Transition("M2", "M3", 500., "cascade"),
            Transition("M2", "D", 10., "back_transfer"),
        ],
    )
    initial = {"D": .7, "C": .1, "M1": .2}
    targets = {"M3", "M2", "M1"}
    # The non-target population has uniform escape rate 6 s^-1 in either
    # state, regardless of the reversible exchange between them.
    escaped = .8 if horizon is None else -.8 * np.expm1(-6 * horizon)
    expected = {"M1": .2 + escaped * 2 / 6, "M2": escaped * 3 / 6, "M3": 0.}
    entries = model.first_entry_probabilities(targets, initial, horizon)
    assert list(entries) == ["M1", "M2", "M3"]
    assert entries == pytest.approx(expected)
    assert model.first_hit_probability(targets, initial, horizon) == pytest.approx(sum(expected.values()))
    assert model.first_entry_probabilities(["M3", "M2", "M1", "M1"], initial, horizon) == entries
    assert model.first_entry_probabilities("M1", initial, horizon) == {
        "M1": model.first_hit_probability("M1", initial, horizon),
    }


def test_closed_and_disconnected_classes_have_correct_event_limits():
    model = AntennaKinetics(
        ["start", "trap", "cycle_a", "cycle_b", "unused"],
        [
            Transition("start", "trap", 2., "capture"),
            Transition("start", "cycle_a", 2., "capture"),
            Transition("trap", "trap", 5., "radiative", "trap"),
            Transition("cycle_a", "cycle_b", 3., "cycle"),
            Transition("cycle_b", "cycle_a", 4., "cycle"),
            Transition("cycle_b", "unused", 0., "disabled"),
            Transition("unused", "unused", 1., "radiative", "unused"),
        ],
    )
    initial = {"start": 1.}
    assert model.generator[1, 1] == 0.
    np.testing.assert_allclose(
        model.integrated_events(initial), [.5, .5, np.inf, np.inf, np.inf, 0., 0.],
    )
    assert model.first_hit_probability("cycle_b", initial) == pytest.approx(.5)
    assert model.first_hit_probability(["cycle_b", "trap"], initial) == pytest.approx(1.)
    assert model.first_hit_probability("unused", initial) == 0.
    assert model.first_hit_probability([], initial) == 0.
    assert np.isinf(model.photon_yield(initial, "trap"))
    assert model.photon_yield(initial, "unused") == 0.


def test_weak_escape_from_fast_recurrent_pair_is_resolved_at_infinite_time():
    model = AntennaKinetics(
        ["A", "B", "target"],
        [
            Transition("A", "B", 1e12, "transfer"),
            Transition("B", "A", 2e12, "back_transfer"),
            Transition("A", None, 1e-5, "radiative", "A"),
            Transition("B", "target", 2e-5, "transfer"),
        ],
    )
    initial = {"A": 1.}
    counts = model.integrated_events(initial)
    np.testing.assert_allclose(counts, [5e16, 5e16, .5, .5])
    assert model.first_hit_probability("target", initial) == pytest.approx(.5)
    assert model.photon_yield(initial, "A") == pytest.approx(.5)


@pytest.mark.parametrize("loss, horizon", [(0., 1e-3), (1e3, 1e-3), (1e-5, 1e5)])
def test_fast_reversible_exchange_resolves_closed_limits_and_slow_escape(loss, horizon):
    forward, reverse = 1e12, 2e12
    model = AntennaKinetics(
        ["A", "B"],
        [
            Transition("A", "B", forward, "transfer"),
            Transition("B", "A", reverse, "back_transfer"),
            Transition("A", None, loss, "radiative", "A"),
            Transition("B", None, 2 * loss, "loss"),
        ],
    )
    initial = {"A": 1.}
    times = np.array([0., 2e-13, 1e-10, horizon])
    a, b = forward + loss, reverse + 2 * loss
    fast = (a + b + np.sqrt((a - b)**2 + 4 * forward * reverse)) / 2
    slow = (2 * forward * loss + reverse * loss + 2 * loss**2) / fast

    def response(exponential):
        slow_term, fast_term = exponential(slow), exponential(fast)
        return np.stack(
            [(fast - a) * slow_term + (a - slow) * fast_term,
             forward * (slow_term - fast_term)],
            axis=-1,
        ) / (fast - slow)

    expected = response(lambda rate: np.exp(-rate * times))
    np.testing.assert_allclose(model.populations(times, initial), expected, rtol=2e-12, atol=2e-14)
    occupation = response(lambda rate: -np.expm1(-rate * horizon) / rate if rate else horizon)
    expected_counts = occupation[[0, 1, 0, 1]] * [forward, reverse, loss, 2 * loss]
    np.testing.assert_allclose(model.integrated_events(initial, horizon), expected_counts, rtol=2e-12)


def test_finite_self_event_counts_leave_population_unchanged():
    model = AntennaKinetics(
        ["A"], [Transition("A", "A", 5., "radiative", "same")],
    )
    np.testing.assert_array_equal(model.populations([1., 0., 2.], [1.]), 1.)
    np.testing.assert_array_equal(model.photoluminescence([0., 2.], [1.], "same"), [5., 5.])
    assert model.photon_yield([1.], "same", 0.) == 0.
    assert model.photon_yield([1.], "same", 2.) == pytest.approx(10.)


def test_invalid_inputs_have_clear_errors():
    with pytest.raises(ValueError, match="unique"):
        AntennaKinetics(["A", "A"], [])
    with pytest.raises(ValueError, match="unknown state"):
        AntennaKinetics(["A"], [Transition("A", "B", 1., "transfer")])
    with pytest.raises(ValueError, match="nonnegative"):
        Transition("A", None, -1., "loss")
    with pytest.raises(ValueError, match="finite"):
        Transition("A", None, float("inf"), "loss")
    with pytest.raises(ValueError, match="radiative"):
        Transition("A", None, 1., "loss", "green")

    model = AntennaKinetics(["A", "B"], [])
    with pytest.raises(ValueError, match="sum to one"):
        model.integrated_events({"A": .75})
    with pytest.raises(ValueError, match="nonnegative"):
        model.populations([-1.], {"A": 1.})
    with pytest.raises(ValueError, match="observation times must be real"):
        model.populations(np.array([1. + 1j]), {"A": 1.})
    with pytest.raises(ValueError, match="nonnegative"):
        model.first_hit_probability("A", {"A": 1.}, -1.)
    with pytest.raises(ValueError, match="unknown state"):
        model.first_entry_probabilities(["A", "unknown"], {"A": 1.})
    assert model.first_entry_probabilities([], {"A": 1.}) == {}
    assert model.populations([], {"A": 1.}).shape == (0, 2)
    assert model.integrated_events({"A": 1.}).size == 0
