"""Competing transfer channels with a conserved total donor exit rate."""

from __future__ import annotations

from collections.abc import Mapping
from math import fsum

import numpy as np
from numpy.typing import ArrayLike

from .antenna_kinetics import AntennaKinetics, Transition, _nonnegative_scalar
from .antenna_rise import Window, _probe_weights, _raw_signal, _response, _trace, _window


def split_transfer(
    network: AntennaKinetics, source: str, fractions: Mapping[str, float], *, kind: str,
) -> AntennaKinetics:
    """Redistribute the sum of selected rates over two or more named targets.

    Only events from `source` with the given `kind` and a listed target are
    pooled. A missing edge can receive a positive share. Other events, such
    as donor loss or a third unlisted channel, keep their original rates.
    The fractions refer to events within this pool, conditional on transfer.
    The original network is unchanged.
    """
    if len(fractions) < 2 or source not in network.states or source in fractions:
        raise ValueError("supply a source and at least two distinct other targets")
    if set(fractions) - set(network.states) or kind == "radiative":
        raise ValueError("select known targets and a nonradiative transfer kind")
    shares = {s: _nonnegative_scalar(f, "fraction") for s, f in fractions.items()}
    if abs(fsum(shares.values()) - 1.0) > 1.e-12:
        raise ValueError("transfer fractions must sum to one")
    remaining, selected = [], []
    for event in network.transitions:
        if event.source == source and event.kind == kind and event.target in shares:
            selected.append(event.rate_s)
        else:
            remaining.append(event)
    rate = fsum(selected)
    if not rate:
        raise ValueError("no positive transfer rate for the selected source, kind and targets")
    remaining.extend(Transition(source, s, rate * f, kind) for s, f in shares.items())
    return AntennaKinetics(network.states, remaining)


def _profile_ranges(grid, selected):
    """Keep disjoint sets disjoint, including isolated endpoints."""
    starts = np.flatnonzero(selected & ~np.r_[False, selected[:-1]])
    ends = np.flatnonzero(selected & ~np.r_[selected[1:], False])
    return [[float(grid[i]), float(grid[j])] for i, j in zip(starts, ends)]


def fit_transfer_branching(
    network: AntennaKinetics,
    initial: Mapping[str, float],
    times_s: ArrayLike,
    signal: ArrayLike,
    *,
    source: str,
    targets: tuple[str, str],
    kind: str,
    probe: str | Mapping[str, float],
    fit_window_s: Window,
    gain_window_s: Window,
    checks_s: Mapping[str, Window] | None = None,
    response: tuple[ArrayLike, ArrayLike] | None = None,
    resolution: float = 0.02,
    grid_size: int = 1001,
) -> dict:
    """Profile the share of the selected transfer rate going to targets[0].

    The endpoints and all mixtures share the total exit rate. Each trial
    receives one gain estimated on a later calibration interval. Choose the
    fraction by the residual on the fit interval alone. Optional checks
    use that fraction and gain without refitting. Times are in seconds and
    windows exclude their upper bound. Probe and response conventions match
    compare_rise_predictions.

    Without a path back to the donor, raw signals are affine in the split.
    For networks with feedback each grid point is propagated independently.
    The profile ranges lie within an additive normalized RMSE margin of
    the minimum. They are descriptive, not confidence intervals. A flat
    profile after gain calibration returns no point estimate. Results
    depend on the supplied detector weights, losses and network topology.
    """
    if isinstance(targets, str) or len(targets) != 2 or targets[0] == targets[1]:
        raise ValueError("two distinct targets are required")
    if not isinstance(grid_size, int) or grid_size < 3:
        raise ValueError("grid_size must be an integer of at least three")
    resolution = _nonnegative_scalar(resolution, "resolution")
    times, y = _trace(times_s, signal)
    peak = float(np.max(np.abs(y)))
    if not peak:
        raise ValueError("a zero trace has no intensity scale")
    if gain_window_s[0] < fit_window_s[1]:
        raise ValueError("the gain window must follow the fit window")
    windows = {"fit": fit_window_s, "gain": gain_window_s}
    if checks_s:
        if windows.keys() & checks_s.keys():
            raise ValueError("fit and gain are reserved window names")
        windows.update(checks_s)
    masks = {key: _window(times, bounds, key) for key, bounds in windows.items()}
    fit, gain = masks["fit"], masks["gain"]
    if any(np.any(masks[key] & (fit | gain)) for key in checks_s or {}):
        raise ValueError("checks must exclude fit and gain samples")
    weights = _probe_weights(probe)
    delays, masses = _response(response)
    first, second = targets

    def propagate(f):
        net = split_transfer(network, source, {first: f, second: 1.0 - f}, kind=kind)
        return _raw_signal(net, initial, times, weights, delays, masses)

    raw_zero = propagate(0.)
    raw_one = propagate(1.)
    # Changing only outgoing edges of source cannot create or destroy a
    # path from a target to its *first* visit to source.
    feedback = any(network._reachable[network.states.index(source), network.states.index(t)]
                   for t in targets)

    def predict(f):
        if f == 0.:
            raw = raw_zero
        elif f == 1.:
            raw = raw_one
        elif feedback:
            raw = propagate(f)
        else:
            raw = f * raw_one + (1. - f) * raw_zero
        scale = float(np.max(raw[gain]))
        if not scale:
            if np.any(raw):
                raise ValueError("predicted signal has no support in the gain window")
            return None, raw
        unit = raw[gain] / scale
        factor = max(0., float(unit @ y[gain] / (unit @ unit))) / scale
        return factor, factor * raw

    grid = np.linspace(0., 1., grid_size)
    errors = np.empty_like(grid)
    supported = np.zeros(grid_size, dtype=bool)
    for i, f in enumerate(grid):
        factor, prediction = predict(f)
        supported[i] = factor is not None and factor > 0.
        errors[i] = np.sqrt(np.mean(((prediction[fit] - y[fit]) / peak)**2))
    minimum = float(errors.min())
    # One dark endpoint may rule out that endpoint while the remaining
    # profiles differ only by an arbitrary detector scale.
    flat = supported.sum() < 2 or np.ptp(errors[supported]) < 1.e-12
    minima = np.flatnonzero(np.abs(errors - minimum) < 1.e-12)
    index = None if flat or len(minima) != 1 or not supported[minima[0]] else int(minima[0])

    def summary(f):
        factor, prediction = predict(f)
        scores = {}
        for key, mask in masks.items():
            residual = (prediction[mask] - y[mask]) / peak
            scores[key] = {
                "points": int(mask.sum()), "normalized_rmse": float(np.sqrt(np.mean(residual**2))),
                "normalized_bias": float(residual.mean()),
            }
        return {"gain": factor, "predicted": prediction.tolist(), "windows": scores}

    return {
        "source": source, "targets": list(targets), "kind": kind, "probe": weights,
        "propagation": "network" if feedback else "affine",
        "time_s": times.tolist(), "observed": y.tolist(), "peak": peak,
        "response": {"delays_s": delays.tolist(), "masses": masses.tolist()},
        "windows_s": {k: list(map(float, v)) for k, v in windows.items()},
        "masks": {k: mask.tolist() for k, mask in masks.items()},
        "fraction": None if index is None else float(grid[index]),
        "best": None if index is None else summary(grid[index]),
        "endpoints": {"first": summary(1.), "second": summary(0.)},
        "profile": {
            "fraction": grid.tolist(), "normalized_rmse": errors.tolist(),
            "resolution": resolution, "minimum": minimum,
            "ranges": _profile_ranges(grid, errors <= minimum + resolution),
        },
    }
