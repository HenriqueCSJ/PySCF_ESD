"""Synthetic checks for decay-calibrated predictions of held-out rises."""

import numpy as np
import pytest

from pyscf_esd import (
    AntennaKinetics, Transition, assess_rise_contrast, compare_rise_predictions,
    fit_decay_lifetime, gaussian_response,
)


def _networks():
    states = ("source A", "emitter B")
    transfer = Transition(*states, 1., "transfer")
    return {
        "fed": AntennaKinetics(states, [transfer]),
        "reordered": AntennaKinetics(states[::-1], [transfer]),
        "dark": AntennaKinetics(states, []),
    }


def test_only_decay_samples_set_lifetime_and_gains():
    pytest.importorskip("scipy")
    t = np.arange(14.)
    signal = 3. * np.exp(-t / 2.5)
    decay = (4., 13.)
    fit = fit_decay_lifetime(t, signal, decay)
    assert fit["lifetime_s"] == pytest.approx(2.5, rel=2e-6)
    assert fit["points"] == 9

    def predict(y):
        return compare_rise_predictions(
            _networks(), {"source A": 1.}, t, y, probe="emitter B",
            rise_window_s=(0., 4.), gain_window_s=decay, checks_s={"late_rise": (2., 4.)},
        )

    before = predict(signal)
    signal[:4] = -100.
    signal[13] = 500.
    assert fit_decay_lifetime(t, signal, decay) == fit
    after = predict(signal)
    for name, model in before["models"].items():
        assert model["gain"] == after["models"][name]["gain"]
        np.testing.assert_array_equal(model["predicted"], after["models"][name]["predicted"])
    assert before["models"]["fed"]["windows"]["rise"] != after["models"]["fed"]["windows"]["rise"]


def test_discrete_response_is_causal_on_irregular_samples_and_uses_state_labels():
    t = np.array([-.25, 0., .2, .6, 1., 2., 4., 7.])
    # For irreversible feeding at unit rate the second population is 1 - exp(-t).
    expected = -np.expm1(-np.maximum(t, 0.)) - 3. * np.expm1(-np.maximum(t - 1., 0.))
    result = compare_rise_predictions(
        _networks(), {"source A": 1.}, t, expected, probe={"emitter B": 2.},
        rise_window_s=(-1., 2.), gain_window_s=(2., 8.), response=([0., 1.], [1., 3.]),
        crossing_level=.5,
    )
    for name in ("fed", "reordered"):
        model = result["models"][name]
        assert model["gain"] == pytest.approx(2.)
        np.testing.assert_allclose(model["predicted"], expected, atol=1e-14)
        assert model["windows"]["rise"]["normalized_rmse"] < 1e-14
        assert model["crossing"]["time_s"] == pytest.approx(np.interp(.5, expected, t))
    assert result["separations"][0]["normalized_rms_difference"]["rise"] < 1e-14
    dark = result["models"]["dark"]
    assert dark["gain"] is None
    assert dark["crossing"]["status"] == "unreached"
    np.testing.assert_array_equal(dark["predicted"], np.zeros_like(t))


def test_first_crossing_and_left_censoring_use_only_available_rise():
    result = compare_rise_predictions(
        _networks(), {"source A": 1.}, np.arange(1., 8.), [.2, .6, .1, .8, .9, 1., 1.],
        probe="emitter B", rise_window_s=(1., 5.), gain_window_s=(5., 8.), crossing_level=.5,
    )
    assert result["observed_crossing"]["time_s"] == pytest.approx(1.75)
    assert result["models"]["fed"]["crossing"] == {
        "status": "left_censored", "upper_bound_s": 1., "time_s": None,
    }


def test_gaussian_masses_have_requested_width_and_unit_area():
    fwhm = 2.3e-9
    delays, masses = gaussian_response(fwhm)
    assert masses.sum() == pytest.approx(1.)
    assert abs(delays @ masses) < 1e-14 * fwhm
    assert (delays / fwhm)**2 @ masses == pytest.approx(1. / (8. * np.log(2.)))
    np.testing.assert_array_equal(gaussian_response(0.), [[0.], [1.]])


def test_reachable_probe_with_vanishing_calibration_signal_is_not_dark():
    model = AntennaKinetics(["A"], [Transition("A", None, 1., "loss")])
    with pytest.raises(ValueError, match="no support"):
        compare_rise_predictions(
            {"one": model, "two": model}, {"A": 1.}, [0., 1., 1000.], [1., .4, .01],
            probe="A", rise_window_s=(0., 2.), gain_window_s=(900., 1100.),
        )


@pytest.mark.parametrize("rise, checks", [
    ((0., 4.), None), ((0., 3.), {"overlap": (2., 4.)}), ((0., 3.), {"gain": (1., 2.)}),
])
def test_rejects_reuse_of_calibration_samples(rise, checks):
    with pytest.raises(ValueError, match="gain"):
        compare_rise_predictions(
            _networks(), {"source A": 1.}, np.arange(6.), np.ones(6), probe="emitter B",
            rise_window_s=rise, gain_window_s=(3., 6.), checks_s=checks,
        )


def test_contrast_keeps_absolute_error_and_preference_separate():
    t = np.arange(1., 9.)
    source = {"source A": 1.}
    networks = _networks()

    def compare(first, second):
        return compare_rise_predictions(
            {"one": networks[first], "two": networks[second]}, source, t, np.ones_like(t),
            probe="emitter B", rise_window_s=(1., 4.), gain_window_s=(5., 9.),
        )

    options = dict(resolution=0.02, error_limit=0.10)
    a, b = compare("fed", "dark"), compare("dark", "fed")
    result = assess_rise_contrast({"primary": a}, **options)
    assert result["preferred"] == "one"
    assert not any(result["checks"]["primary"]["rise"]["absolute_pass"].values())
    assert assess_rise_contrast({"first": a, "second": b}, **options)["preferred"] is None
    same = compare("fed", "reordered")
    assert assess_rise_contrast({"same": same}, **options)["preferred"] is None
    b["observed"][0] = 99.
    with pytest.raises(ValueError, match="observations"):
        assess_rise_contrast({"first": a, "second": b}, **options)


def test_eu_paths_use_decay_gains_and_keep_downstream_tie():
    import json
    from pathlib import Path
    import runpy

    pytest.importorskip("scipy")
    example = Path(__file__).resolve().parents[1] / "examples" / "validate_antenna_eu_gd.py"
    replay = runpy.run_path(str(example))
    report = replay["compare_paths"](replay["_DATA"])
    json.dumps(report, allow_nan=False)
    assert report["decay_fits"]["490"]["lifetime_s"] == pytest.approx(1.795e-9, abs=1e-12)
    assert report["decay_fits"]["585"]["lifetime_s"] == pytest.approx(1.429e-6, abs=1e-9)
    for nm, counts in (("490", (27, 26)), ("585", (60, 50)), ("615", (109, 21))):
        channel = report["channels"][nm]
        rise, gain = (np.array(channel["masks"][k]) for k in ("rise", "gain"))
        assert (rise.sum(), gain.sum()) == counts
        assert not np.any(rise & gain)
        for model in channel["models"].values():
            predicted = np.array(model["predicted"])
            observed = np.array(channel["observed"])
            # The gain least-squares normal equation holds on the decay alone.
            assert abs(predicted[gain] @ (observed - predicted)[gain]) < 1e-10
    assert report["channels"]["490"]["models"]["direct"]["gain"] is None
    assert report["contrasts"]["585"]["preferred"] == "cascade"
    primary = report["contrasts"]["585"]["checks"]["primary"]["rise"]
    assert primary["normalized_rmse"] == pytest.approx({"direct": .49584, "cascade": .11328}, abs=.0001)
    assert not any(primary["absolute_pass"].values())
    assert report["contrasts"]["615"]["preferred"] is None
    assert all(report["contrasts"]["615"]["checks"]["primary"]["rise"]["absolute_pass"].values())
    assert report["channels"]["615"]["models"]["cascade"]["windows"]["late_tail"]["normalized_rmse"] > .1
