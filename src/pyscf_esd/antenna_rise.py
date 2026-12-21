"""Predict withheld optical rises from prepared first-order kinetic networks."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

import numpy as np
from numpy.typing import ArrayLike

from .antenna_kinetics import AntennaKinetics, _nonnegative_scalar, _real_array


Window = tuple[float, float]


def _trace(times_s, signal):
    t = _real_array(times_s, "times_s")
    y = _real_array(signal, "signal")
    if t.ndim != 1 or t.size == 0 or t.shape != y.shape or np.any(np.diff(t) <= 0):
        raise ValueError("supply matching vectors with strictly increasing times")
    return t, y


def _window(t, bounds, name):
    start, stop = _real_array(bounds, name)
    if np.ndim(start) or np.ndim(stop) or start >= stop:
        raise ValueError(f"{name} requires an increasing pair of times")
    selected = (t >= start) & (t < stop)
    if not selected.any():
        raise ValueError(f"no samples in {name}")
    return selected


def fit_decay_lifetime(times_s: ArrayLike, signal: ArrayLike, window_s: Window) -> dict:
    """Fit a positive monoexponential in [start, stop) seconds, with zero background.

    Choose a resolved decay after the feeding transient. Only the selected
    observations enter the fit. The amplitude refers to the first of them.
    Requires SciPy.
    """
    from scipy.optimize import minimize_scalar

    times, signal = _trace(times_s, signal)
    selected = _window(times, window_s, "decay")
    if selected.sum() < 6:
        raise ValueError("a decay fit requires at least six samples")
    elapsed = times[selected] - times[selected][0]
    y = signal[selected]
    span = elapsed[-1]

    def fit(log_ratio):
        basis = np.exp(-elapsed / (span * np.exp(log_ratio)))
        amplitude = max(0.0, float(basis @ y / (basis @ basis)))
        return float(np.linalg.norm(y - amplitude * basis)**2)

    fitted = minimize_scalar(fit, bounds=(-7.0, 7.0), method="bounded")
    if not fitted.success or abs(fitted.x) > 6.9:
        raise ValueError("the selected decay interval did not resolve a lifetime")
    return {
        "lifetime_s": float(span * np.exp(fitted.x)),
        "time_window_s": list(map(float, window_s)), "points": int(selected.sum()),
        "rmse_signal_units": float(np.sqrt(fitted.fun / len(y))),
    }


def gaussian_response(fwhm_s: float, *, order: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature delays and probability masses for a centered Gaussian IRF."""
    width = _nonnegative_scalar(fwhm_s, "fwhm_s")
    if width == 0:
        return np.zeros(1), np.ones(1)
    if isinstance(order, bool) or not isinstance(order, int) or order < 2:
        raise ValueError("Gaussian quadrature requires at least two nodes")
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return nodes * (width / (2 * np.sqrt(np.log(2)))), weights / np.sqrt(np.pi)


def _response(response):
    if response is None:
        return gaussian_response(0.0)
    delays, weights = (_real_array(v, "response") for v in response)
    if (delays.ndim != 1 or delays.shape != weights.shape or np.any(weights < 0)
            or not np.isfinite(weights.sum()) or weights.sum() <= 0):
        raise ValueError("response requires paired delays and nonnegative masses of positive sum")
    return delays, weights / weights.sum()


def _crossing(times, values, level):
    if values[0] >= level:
        return {"status": "left_censored", "time_s": None, "upper_bound_s": float(times[0])}
    reached = np.flatnonzero(values >= level)
    if not len(reached):
        return {"status": "unreached", "time_s": None}
    i = reached[0]
    weight = (level - values[i-1]) / (values[i] - values[i-1])
    return {"status": "interpolated", "time_s": float(times[i-1] + weight * (times[i] - times[i-1]))}


def _probe_weights(probe):
    weights = {probe: 1.0} if isinstance(probe, str) else dict(probe)
    weights = {k: _nonnegative_scalar(v, "probe weight") for k, v in weights.items()}
    if not any(weights.values()):
        raise ValueError("probe needs a positive weight")
    return weights


def _raw_signal(network, initial, times, weights, delays, mass):
    """Convolve populations before any observational scaling."""
    if weights.keys() - set(network.states):
        raise ValueError("unknown probe state")
    elapsed = times[:, None] - delays
    causal = elapsed >= 0
    detector = np.array([weights.get(k, 0.0) for k in network.states])
    samples = np.zeros_like(elapsed)
    samples[causal] = network.populations(elapsed[causal], initial) @ detector
    return samples @ mass


def _convolved_populations(network, initial, times, delays, mass):
    """Evaluate the causal population response on one detector time grid."""
    elapsed = times[:, None] - delays
    causal = elapsed >= 0.
    samples = np.zeros((*elapsed.shape, len(network.states)))
    samples[causal] = network.populations(elapsed[causal], initial)
    return np.einsum("tds,d->ts", samples, mass)


def compare_rise_predictions(
    networks: Mapping[str, AntennaKinetics],
    initial: Mapping[str, float],
    times_s: ArrayLike,
    signal: ArrayLike,
    *,
    probe: str | Mapping[str, float],
    rise_window_s: Window,
    gain_window_s: Window,
    checks_s: Mapping[str, Window] | None = None,
    response: tuple[ArrayLike, ArrayLike] | None = None,
    crossing_level: float | None = None,
) -> dict:
    """Compare competing networks on the same withheld rise and detector.

    Give a state name or fixed nonnegative optical weights by state. Each
    network gets one nonnegative multiplicative gain from its decay window.
    No baseline, time shifts, rates or rise amplitudes are optimized here.
    Windows are half-open in seconds. Extra checks may overlap the rise but
    cannot reuse gain samples. Residuals are predicted minus observed, scaled
    by the absolute measured peak of the entire trace for reporting only.

    The common response is (delay in seconds, discrete probability mass).
    For a sampled response density include quadrature widths in the masses.
    Populations are zero before excitation. The default is an impulse at zero.
    An optional first upward crossing uses an absolute level on the supplied
    intensity scale and only the sampled rise. Results are JSON serializable.
    """
    if len(networks) < 2:
        raise ValueError("compare at least two kinetic networks")
    times, y = _trace(times_s, signal)
    peak = float(np.max(np.abs(y)))
    if peak == 0:
        raise ValueError("a zero trace has no intensity scale")
    if gain_window_s[0] < rise_window_s[1]:
        raise ValueError("the gain window must follow the rise")
    windows = {"rise": rise_window_s, "gain": gain_window_s}
    if checks_s:
        if windows.keys() & checks_s.keys():
            raise ValueError("rise and gain are reserved window names")
        windows.update(checks_s)
    masks = {name: _window(times, bounds, name) for name, bounds in windows.items()}
    calibration, rise = masks["gain"], masks["rise"]
    if any(np.any(mask & calibration) for name, mask in masks.items() if name != "gain"):
        raise ValueError("check windows must exclude gain samples")
    if crossing_level is not None:
        crossing_level = _nonnegative_scalar(crossing_level, "crossing_level")
    weights = _probe_weights(probe)
    delays, mass = _response(response)
    predictions = {}
    models = {}
    for name, network in networks.items():
        curve = _raw_signal(network, initial, times, weights, delays, mass)
        scale = float(np.max(curve[calibration]))
        if scale == 0:
            if np.any(curve):
                raise ValueError(f"{name} has no support in the gain window")
            # An unreachable probe predicts darkness for every finite gain.
            gain, predicted = None, curve
        else:
            unit = curve[calibration] / scale
            gain = max(0.0, float(unit @ y[calibration] / (unit @ unit))) / scale
            predicted = gain * curve
        predictions[name] = predicted
        scores = {}
        for key, mask in masks.items():
            error = (predicted[mask] - y[mask]) / peak
            scores[key] = {
                "points": int(mask.sum()),
                "normalized_rmse": float(np.sqrt(np.mean(error**2))),
                "normalized_bias": float(error.mean()),
                "normalized_max_error": float(np.max(np.abs(error))),
            }
        models[name] = {"gain": gain, "predicted": predicted.tolist(), "windows": scores}
        if crossing_level is not None:
            models[name]["crossing"] = _crossing(times[rise], predicted[rise], crossing_level)

    separations = []
    for a, b in combinations(predictions, 2):
        difference = (predictions[a] - predictions[b]) / peak
        separations.append({"models": [a, b], "normalized_rms_difference": {
            key: float(np.sqrt(np.mean(difference[mask]**2))) for key, mask in masks.items()
        }})
    result = {
        "time_s": times.tolist(), "observed": y.tolist(), "peak": peak, "probe": weights,
        "windows_s": {k: list(map(float, v)) for k, v in windows.items()},
        "masks": {k: m.tolist() for k, m in masks.items()},
        "response": {"delays_s": delays.tolist(), "masses": mass.tolist()},
        "models": models, "separations": separations,
    }
    if crossing_level is not None:
        result["crossing_level"] = crossing_level
        result["observed_crossing"] = _crossing(times[rise], y[rise], crossing_level)
    return result


def assess_rise_contrast(
    comparisons: Mapping[str, dict],
    *,
    resolution: float,
    error_limit: float,
    windows: tuple[str, ...] = ("rise",),
) -> dict:
    """Compare a pair of hypotheses across supplied sensitivity scenarios.

    Prefer a model only when both its error advantage and the distance
    between predictions exceed the supplied normalized resolution in every
    check. Report absolute agreement separately. These are descriptive
    criteria, not statistical evidence for a branching fraction.
    """
    resolution = _nonnegative_scalar(resolution, "resolution")
    error_limit = _nonnegative_scalar(error_limit, "error_limit")
    if not comparisons or not windows or "gain" in windows:
        raise ValueError("supply scenarios and held-out windows")
    reference = next(iter(comparisons.values()))
    labels = tuple(reference["models"])
    if len(labels) != 2:
        raise ValueError("contrast requires a pair of models")
    checks = {}
    choices = set()
    for name, result in comparisons.items():
        if (result["models"].keys() != reference["models"].keys()
                or any(result[key] != reference[key]
                       for key in ("time_s", "observed", "probe", "windows_s"))):
            raise ValueError("compare the same models, probe, windows and observations")
        checks[name] = {}
        for window in windows:
            errors = {k: result["models"][k]["windows"][window]["normalized_rmse"] for k in labels}
            margin = abs(errors[labels[0]] - errors[labels[1]])
            distance = result["separations"][0]["normalized_rms_difference"][window]
            choice = min(errors, key=errors.get) if min(margin, distance) > resolution else None
            checks[name][window] = {
                "normalized_rmse": errors, "absolute_pass": {k: v <= error_limit for k, v in errors.items()},
                "advantage": margin, "separation": distance, "preferred": choice,
            }
            choices.add(choice)
    return {"preferred": choices.pop() if len(choices) == 1 else None,
            "error_limit": error_limit, "resolution": resolution, "checks": checks}
