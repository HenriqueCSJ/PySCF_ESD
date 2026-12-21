"""Synthetic checks of transfer-rate redistribution and inverse recovery."""

import numpy as np
import pytest

from pyscf_esd import AntennaKinetics, Transition, fit_transfer_branching, split_transfer


def test_pool_preserves_unselected_channels_and_initial_network():
    original = AntennaKinetics(("S", "A", "B", "C", "D"), (
        Transition("S", "A", 7., "jump"), Transition("S", "B", 3., "jump"),
        Transition("S", "D", 2., "jump"), Transition("S", "A", 1., "other"),
        Transition("S", None, 5., "loss"), Transition("B", "A", 3., "jump"),
    ))
    before = original.generator
    split = split_transfer(original, "S", {"A": .2, "B": .3, "C": .5}, kind="jump")
    assert split.states == original.states
    np.testing.assert_array_equal(original.generator, before)
    np.testing.assert_array_equal(split.generator[:, 0], [-18., 3., 3., 5., 2.])
    np.testing.assert_array_equal(split.generator[:, 1:], before[:, 1:])
    assert Transition("S", None, 5., "loss") in split.transitions
    assert Transition("S", "A", 1., "other") in split.transitions


def _network(fraction, back=0.):
    # Construct both edges explicitly, independently of the splitter.
    return AntennaKinetics(("B", "S", "A"), (
        Transition("S", "A", 4. * fraction, "jump"),
        Transition("S", "B", 4. * (1. - fraction), "jump"),
        Transition("B", "A", .75, "feed"), Transition("A", None, .28, "loss"),
        Transition("B", "S", back, "return"),
    ))


_T = np.array([.02, .08, .13, .25, .5, .8, 1., 1.5, 2., 3., 4., 5., 6., 8.])
_INITIAL = {"S": 1.}
_OPTIONS = dict(source="S", targets=("A", "B"), kind="jump", probe={"A": 1., "B": .1},
                fit_window_s=(.25, 3.), gain_window_s=(4., 9.), checks_s={"early": (0., .25)})


@pytest.mark.parametrize("f, back", [(0., 0.), (.3, 0.), (1., 0.), (.3, 1.2)])
def test_recovers_branch_and_gain_from_independently_propagated_data(f, back):
    y = 2.7 * (_network(f, back).populations(_T, _INITIAL) @ [.1, 0., 1.])

    def estimate(data):
        return fit_transfer_branching(_network(0., back), _INITIAL, _T, data, **_OPTIONS, grid_size=11)

    result = estimate(y)
    assert result["propagation"] == ("network" if back else "affine")
    assert result["fraction"] == pytest.approx(f)
    assert result["best"]["gain"] == pytest.approx(2.7)
    np.testing.assert_allclose(result["best"]["predicted"], y, atol=1e-12)
    np.testing.assert_allclose(result["profile"]["fraction"], np.linspace(0., 1., 11))
    assert min(result["profile"]["normalized_rmse"]) < 1e-12
    y[_T < .25] += .7
    altered = estimate(y)
    assert altered["fraction"] == result["fraction"]
    assert altered["best"]["gain"] == pytest.approx(result["best"]["gain"])
    assert altered["best"]["windows"]["early"]["normalized_rmse"] > .1


def test_uninformative_source_trace_returns_no_point_estimate():
    opts = dict(_OPTIONS, probe="S")
    result = fit_transfer_branching(_network(0.), _INITIAL, _T, np.exp(-4. * _T), **opts)
    assert result["fraction"] is None
    assert result["best"] is None


def test_free_gain_can_hide_all_but_one_dark_endpoint():
    y = _network(.3).populations(_T, _INITIAL)[:, 0]
    opts = dict(_OPTIONS, probe="B")
    result = fit_transfer_branching(_network(0.), _INITIAL, _T, y, **opts, grid_size=11)
    assert result["fraction"] is None
    errors = result["profile"]["normalized_rmse"]
    np.testing.assert_allclose(errors[:-1], 0., atol=1e-12)
    assert errors[-1] > .1


@pytest.mark.parametrize("shares", [
    {"A": .9, "B": .9}, {"A": -.2, "B": 1.2}, {"A": .5, "X": .5}, {"S": .2, "A": .8},
])
def test_rejects_invalid_splits(shares):
    with pytest.raises(ValueError):
        split_transfer(_network(0.), "S", shares, kind="jump")


def test_reserved_points_cannot_enter_fraction_fit():
    opts = dict(_OPTIONS, checks_s={"early": (0., .8)})
    with pytest.raises(ValueError):
        fit_transfer_branching(_network(0.), _INITIAL, _T, np.ones_like(_T), **opts)


def test_eu_fraction_replay_conserves_rate_and_exposes_detector_ambiguity():
    import json
    from pathlib import Path
    import runpy

    pytest.importorskip("scipy")
    example = Path(__file__).resolve().parents[1] / "examples" / "validate_antenna_eu_gd.py"
    replay = runpy.run_path(str(example))
    result = replay["fit_paths"](replay["_DATA"])
    json.dumps(result, allow_nan=False)
    primary = result["scenarios"]["primary"]
    assert primary["fit"]["fraction"] == pytest.approx(.254, abs=.001)
    assert primary["full_rise_refit"]["fraction"] == pytest.approx(.179, abs=.001)
    scores = primary["fit"]["best"]["windows"]
    assert scores["fit"]["points"] == 39
    assert scores["early"]["points"] == 21
    assert scores["early"]["normalized_rmse"] == pytest.approx(.09298, abs=.0002)
    assert result["conditional_improvement_in_all_early_tests"]
    for run in result["scenarios"].values():
        q = run["fit"]["fraction"]
        assert run["conditional_first_entry"] == pytest.approx({"Eu_5D1": q, "Eu_5D2": 1.-q})
        assert sum(run["partial_rates_s_inverse"].values()) == pytest.approx(result["total_transfer_s_inverse"])
        assert run["early_test"]["max_profile_vs_network_difference"] < 1e-12
        assert run["alternative_detector"]["max_difference"] < 1e-12
        for nm in ("490", "615"):
            distance = run["channels"][nm]["separations"][0]["normalized_rms_difference"]["rise"]
            assert distance < .001
