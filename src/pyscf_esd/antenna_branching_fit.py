"""Joint inference for two transfer destinations and a competing cascade loss."""

from __future__ import annotations

from collections.abc import Mapping
from math import fsum

import numpy as np

from .antenna_branching import _profile_ranges, split_transfer
from .antenna_kinetics import AntennaKinetics, Transition, _nonnegative_scalar, _real_array
from .antenna_rise import (
    _convolved_populations, _probe_weights, _raw_signal, _response, _trace, _window, gaussian_response,
)


def _probability(value, label):
    number = _nonnegative_scalar(value, label)
    if number > 1:
        raise ValueError(f"{label} must be between zero and one")
    return number


def estimate_feeding_yield(intermediate_signal: float, destination_signal: float) -> float:
    """Divide two integrated signals from the same resolved destination band.

    Supply photons (or common-scale counts) per absorbed pump photon, first
    after preparing the intermediate alone and then the destination alone.
    The relaxed destination must have the same emission response under
    both preparations. Integrate the complete decay and remove overlapping
    emission. This ratio estimates eventual arrival at the destination.
    It equals the immediate feeding yield if no competing exit can later
    populate that destination.
    """
    first = _nonnegative_scalar(intermediate_signal, "intermediate_signal")
    second = _nonnegative_scalar(destination_signal, "destination_signal")
    if second == 0:
        raise ValueError("destination_signal must be positive")
    return _probability(first / second, "feeding yield from selective excitation")


def _prepare_feeding(network, intermediate, direct, settings):
    kind = settings["kind"]
    loss_kind = settings["loss_kind"]
    if ({kind, loss_kind} & {"radiative"} or settings.keys()
            - {"kind", "loss_kind", "yield_bounds", "assumed_yield", "selective_excitation"}):
        raise ValueError("feeding requires a conversion kind, a nonradiative loss kind and optional yield constraints")

    def pooled(event):
        return event.source == intermediate and (
            (event.target == direct and event.kind == kind)
            or (event.target is None and event.kind == loss_kind)
        )

    if any(e.source == intermediate and e.target == direct and not pooled(e)
           and e.rate_s > 0 for e in network.transitions):
        raise ValueError("select all intermediate-to-destination events with the feeding kind")
    pool = fsum(e.rate_s for e in network.transitions if pooled(e))
    exit_rate = -float(network.generator[network.states.index(intermediate),
                                         network.states.index(intermediate)])
    if not pool or not exit_rate:
        raise ValueError("the intermediate needs a positive conversion or selected loss rate")
    # Keeping all other exits fixed limits the maximum attainable branch.
    capacity = min(pool / exit_rate, 1.0)
    retained = tuple(e for e in network.transitions if not pooled(e))
    measured = settings.get("selective_excitation")
    assumed = settings.get("assumed_yield")
    supplied_bounds = settings.get("yield_bounds")
    if assumed is not None and (measured is not None or supplied_bounds is not None):
        raise ValueError("assumed_yield is incompatible with measured feeding constraints")
    if measured is not None:
        central = estimate_feeding_yield(**measured)
        bounds = supplied_bounds if supplied_bounds is not None else (central, central)
        origin = "selective_excitation"
    elif assumed is not None:
        central = _probability(assumed, "assumed_yield")
        bounds = (central, central)
        origin = "assumed"
    else:
        central = None
        bounds = supplied_bounds if supplied_bounds is not None else (0.0, capacity)
        origin = "supplied_bounds" if supplied_bounds is not None else "free"
    low, high = (_probability(v, "yield bound") for v in bounds)
    if high < low or high > capacity + 1.e-12 or (central is not None and not low <= central <= high):
        raise ValueError("yield bounds must include the supplied estimate and fit within the adjustable exit pool")

    def with_yield(eta):
        rate = min(pool, eta * exit_rate)
        events = retained + (
            Transition(intermediate, direct, rate, kind),
            Transition(intermediate, None, pool - rate, loss_kind),
        )
        return AntennaKinetics(network.states, events)

    return with_yield, (low, high), {
        "origin": origin, "input_estimate": central, "yield_bounds": [low, high],
        "maximum_feeding_yield": capacity, "intermediate_exit_s_inverse": exit_rate,
        "selective_excitation": measured,
    }


def _prepare_trace(name, trace, states):
    allowed = {"times_s", "signal", "probe", "probe_origin", "gain", "gain_window_s",
               "fit_window_s", "checks_s", "gaussian_fwhm_s", "response", "signal_unit"}
    if trace.keys() - allowed:
        raise ValueError(f"unknown fields for trace {name}: {sorted(trace.keys() - allowed)}")
    times, observed = _trace(trace["times_s"], trace["signal"])
    peak = float(np.max(np.abs(observed)))
    weights = _probe_weights(trace["probe"])
    origin = trace["probe_origin"]
    if not peak or weights.keys() - set(states) or origin not in ("calibrated", "assumed"):
        raise ValueError(f"{name} needs a nonzero trace, known states and calibrated or assumed probe weights")
    gain = trace.get("gain")
    gain_window = trace.get("gain_window_s")
    if gain is not None:
        gain = _nonnegative_scalar(gain, "gain")
    if (gain is None) == (gain_window is None) or gain == 0.:
        raise ValueError(f"{name} requires exactly one positive fixed gain or a gain window")
    windows = {}
    if "fit_window_s" in trace:
        windows["fit"] = trace["fit_window_s"]
    if gain_window is not None:
        windows["gain"] = gain_window
    checks = trace.get("checks_s", {})
    if {"fit", "gain"} & checks.keys():
        raise ValueError("fit and gain are reserved window names")
    windows.update(checks)
    masks = {key: _window(times, limits, f"{name} {key}") for key, limits in windows.items()}
    occupied = np.zeros(times.size, dtype=bool)
    for mask in masks.values():
        if np.any(occupied & mask):
            raise ValueError(f"{name} windows may not reuse the same sample")
        occupied |= mask
    if "response" in trace and "gaussian_fwhm_s" in trace:
        raise ValueError("supply a sampled or Gaussian instrument response")
    delays, mass = (_response((trace["response"]["delays_s"], trace["response"]["masses"]))
                    if "response" in trace else gaussian_response(trace.get("gaussian_fwhm_s", 0.)))
    return {"name": name, "times": times, "observed": observed, "peak": peak, "probe": weights,
            "probe_origin": origin, "gain": gain, "windows": windows, "masks": masks,
            "delays": delays, "mass": mass, "signal_unit": trace.get("signal_unit", "a.u.")}


def _prediction(raw, trace):
    """Scale every trial on the decay window, broadcasting over trial rows."""
    if trace["gain"] is not None:
        factor = np.full(raw.shape[:-1], trace["gain"])
        return factor, raw * factor[..., None]
    selected = trace["masks"]["gain"]
    basis = raw[..., selected]
    amplitude = np.max(np.abs(basis), axis=-1)
    scaled = np.divide(basis, amplitude[..., None], out=np.zeros_like(basis),
                       where=amplitude[..., None] > 0.)
    denominator = np.sum(scaled**2, axis=-1)
    coefficient = np.divide(scaled @ trace["observed"][selected], denominator,
                            out=np.zeros_like(denominator), where=denominator > 0.)
    factor = np.divide(np.maximum(0., coefficient), amplitude, out=np.zeros_like(amplitude),
                       where=amplitude > 0.)
    return factor, raw * factor[..., None]


def _optical_signal(network, initial, trace, probe=None):
    return _raw_signal(network, initial, trace["times"], trace["probe"] if probe is None else probe,
                       trace["delays"], trace["mass"])


def _trace_result(trace, initial, models):
    fit = models["fit"]
    populations = _convolved_populations(fit, initial, trace["times"], trace["delays"], trace["mass"])
    raw = {state: populations[:, fit.states.index(state)] * weight
           for state, weight in trace["probe"].items() if weight}
    fitted_gain, fitted = _prediction(sum(raw.values()), trace)
    # The fitted detector scale applies to the sum and every contribution.
    contributions = {state: (fitted_gain * values).tolist() for state, values in raw.items()}
    observed = trace["observed"]
    decoded = {"fit": fitted.tolist()}
    scores = {}
    for label, model in models.items():
        predicted = fitted if label == "fit" else _prediction(_optical_signal(model, initial, trace), trace)[1]
        residual = (predicted - observed) / trace["peak"]
        decoded[label] = predicted.tolist()
        scores[label] = {name: {"n": int(mask.sum()), "nrmse": float(np.sqrt(np.mean(residual[mask]**2)))}
                         for name, mask in trace["masks"].items()}
    return {"times_s": trace["times"].tolist(), "observed": observed.tolist(), "predictions": decoded,
            "contributions": contributions, "windows_s": {k: list(v) for k, v in trace["windows"].items()},
            "roles": [next((label for label, mask in trace["masks"].items() if mask[i]), "display")
                      for i in range(len(observed))],
            "residual_normalized": ((fitted - observed) / trace["peak"]).tolist(),
            "scores": scores, "gain": float(fitted_gain), "gain_source": "fixed" if trace["gain"] else "decay_window",
            "probe": trace["probe"], "probe_origin": trace["probe_origin"], "signal_unit": trace["signal_unit"],
            "response": {"delays_s": trace["delays"].tolist(), "masses": trace["mass"].tolist()}}


def _validate_selective_calibration(network, intermediate, direct):
    """Reject a same-band yield ratio when it includes indirect arrivals."""
    destination = network.states.index(direct)
    for edge in network.transitions:
        if (edge.source == intermediate and edge.rate_s > 0
                and edge.target not in (None, intermediate, direct)
                and network._reachable[destination, network.states.index(edge.target)]):
            raise ValueError(
                "Selective excitation measures eventual feeding when a competing exit can reach "
                "the destination. Supply independently determined per-exit yield bounds instead."
            )


def _resolve_fraction_sensitivity(fraction, feeding_yield, bounds, signals):
    """Check whether a change in yield can cancel the fraction sensitivity.

    Use derivatives of the fitted signal after re-estimating any nuisance
    detector gains. A finite grid can give a unique minimum on a continuous
    ridge. Distinct signal derivatives guard against that discretization.
    """
    step = 1.e-6

    def slope(x, limits, signal):
        low = max(x - step, limits[0])
        high = min(x + step, limits[1])
        return (signal(high) - signal(low)) / (high - low)

    fraction_slope = slope(fraction, (0., 1.), lambda f: signals(f, feeding_yield))
    fraction_norm = np.linalg.norm(fraction_slope)
    if fraction_norm < 1.e-10:
        return False
    if bounds[0] == bounds[1]:
        return True

    yield_slope = slope(feeding_yield, bounds, lambda eta: signals(fraction, eta))
    yield_norm = np.linalg.norm(yield_slope)
    if yield_norm < 1.e-10:
        return True
    unit = yield_slope / yield_norm
    projected = (fraction_slope @ unit) * unit
    # The relative tolerance allows for first-order derivative error at
    # either physical boundary and numerical noise from kinetic propagation.
    return np.linalg.norm(fraction_slope - projected) > 1.e-5 * fraction_norm


def fit_antenna_branching(
    network: AntennaKinetics,
    initial: Mapping[str, float],
    *,
    source: str,
    targets: tuple[str, str],
    kind: str,
    traces: Mapping[str, dict],
    feeding: Mapping | None = None,
    fraction_points: int = 201,
    yield_points: int = 41,
    resolution: float = .02,
) -> dict:
    """Fit two transfer destinations to optical traces of one preparation.

    The first target is the direct destination. A positive total rate for
    the selected donor edges must be present in the network. Optional
    feeding settings vary the branching ratio from the second target to
    the first while preserving the intermediate lifetime and other exits.
    The yield can be free, restricted by bounds, assumed, or constrained
    using two selective-excitation integrated signals.

    Each trace supplies time in seconds, signal, fixed probe weights and
    either a fixed gain or disjoint gain window. Only traces with a fit
    window select the model. Their normalized mean square errors receive
    equal weight. The profile margin is additive in normalized RMSE and
    describes sensitivity over the supplied domain without a confidence
    level. A numerical optimum under assumed optics is returned separately
    from the physical estimate. The local signal sensitivity is checked
    after profiling detector gains, so a unique grid minimum alone does
    not imply that fraction and yield can be separated. A report preserves
    pure endpoints, fitted signals, state contributions and check scores.
    """
    if isinstance(targets, str) or len(targets) != 2 or len(set(targets)) != 2:
        raise ValueError("two ordered and distinct targets are required")
    if any(type(v) is not int or v < 3 for v in (fraction_points, yield_points)):
        raise ValueError("profile point counts must be integers of at least three")
    resolution = _nonnegative_scalar(resolution, "resolution")
    direct, intermediate = targets
    # Validate endpoints and derive the pooled transfer rate once.
    first = split_transfer(network, source, {direct: 1., intermediate: 0.}, kind=kind)
    total = fsum(e.rate_s for e in first.transitions
                 if e.source == source and e.target in targets and e.kind == kind)
    change_yield, bounds, feed = ((lambda _: network), (0., 0.), None)
    if feeding is not None:
        change_yield, bounds, feed = _prepare_feeding(network, intermediate, direct, feeding)
    channels = [_prepare_trace(name, data, network.states) for name, data in traces.items()]
    fit_channels = [trace for trace in channels if "fit" in trace["masks"]]
    if not fit_channels:
        raise ValueError("at least one trace must supply a fit window")
    fractions = np.linspace(0., 1., fraction_points)
    yields = np.linspace(*bounds, yield_points if bounds[0] != bounds[1] else 1)
    errors = np.zeros((yields.size, fractions.size))
    supported = np.zeros(errors.shape, dtype=bool)

    def split(base, f):
        return split_transfer(base, source, {direct: f, intermediate: 1. - f}, kind=kind)

    if feed and feed["origin"] == "selective_excitation":
        # Test all paths that can be enabled by the adjustable branches.
        topology = split(change_yield(feed["maximum_feeding_yield"]), .5)
        _validate_selective_calibration(topology, intermediate, direct)

    for i, eta in enumerate(yields):
        base = change_yield(eta)
        low, high = split(base, 0.), split(base, 1.)
        donor = base.states.index(source)
        returns = any(base._reachable[donor, base.states.index(state)] for state in targets)
        # An affine response uses the two exact endpoint propagations. If
        # either target can return to the donor, propagate each mixture.
        networks = [split(base, f) for f in fractions] if returns else None
        cached = {}
        for trace in fit_channels:
            if networks is None:
                # Different probes can observe the same prepared populations
                # with identical time sampling and instrument response.
                key = tuple(trace[k].tobytes() for k in ("times", "delays", "mass"))
                if key not in cached:
                    cached[key] = tuple(_convolved_populations(net, initial, trace["times"],
                                                              trace["delays"], trace["mass"])
                                        for net in (low, high))
                weights = [trace["probe"].get(state, 0.) for state in low.states]
                start, stop = (pop @ weights for pop in cached[key])
                raw = start + fractions[:, None] * (stop - start)
            else:
                raw = np.array([_optical_signal(net, initial, trace) for net in networks])
            factor, prediction = _prediction(raw, trace)
            fit = trace["masks"]["fit"]
            residual = (prediction[:, fit] - trace["observed"][fit]) / trace["peak"]
            errors[i] += np.mean(residual**2, axis=1)
            supported[i] |= (factor > 0.) & np.any(raw[:, fit] > 0., axis=1)

    errors = np.sqrt(errors / len(fit_channels))
    row, col = np.unravel_index(errors.argmin(), errors.shape)
    optimum = errors[row, col]
    near = errors <= optimum + resolution
    ranges = _profile_ranges(fractions, near.any(axis=0))
    candidates = np.abs(errors - optimum) <= 1.e-12
    unique_branch = supported[row, col] and (candidates.any(axis=0).sum() == 1)
    # Positive data at one wavelength with arbitrary detector scale can
    # trade off initial population, cascade loss, and emitting brightness.
    reasons = []
    if any(trace["probe_origin"] != "calibrated" for trace in fit_channels):
        reasons.append("Detector weights assumed in at least one fitted channel.")
    if feed and feed["origin"] == "assumed":
        reasons.append("The intermediate feeding yield was assumed.")
    if feed and feed["origin"] == "free" and not any(trace["gain"] is not None for trace in fit_channels):
        reasons.append("The feeding yield and all fitted channel amplitudes lack independent calibration.")
    if not unique_branch or ranges == [[0., 1.]]:
        reasons.append("The profile does not resolve a transfer fraction on the supplied grid.")
    trial_f = float(fractions[col])
    trial_eta = float(yields[row])

    def fit_signals(f, eta):
        model = split(change_yield(eta), f)
        parts = []
        for trace in fit_channels:
            mask = trace["masks"]["fit"]
            predicted = _prediction(_optical_signal(model, initial, trace), trace)[1]
            parts.append(predicted[mask] / (trace["peak"] * np.sqrt(mask.sum())))
        return np.concatenate(parts)

    if not reasons and not _resolve_fraction_sensitivity(trial_f, trial_eta, bounds, fit_signals):
        reasons.append("Fraction changes cannot be resolved independently of yield and detector scaling.")
    physical = unique_branch and not reasons
    base = change_yield(trial_eta)
    fitted = split(base, trial_f)
    entries = fitted.first_entry_probabilities(targets, initial)
    rate = {direct: total * trial_f, intermediate: total * (1. - trial_f)}
    result = {
        "source": source, "targets": list(targets), "kind": kind,
        "status": "resolved_with_calibration" if physical else "indeterminate",
        "reasons": reasons, "fraction": trial_f if physical else None,
        "conditional_fraction": trial_f if unique_branch else None,
        "total_rate_s_inverse": total, "scenario_partial_rates_s_inverse": rate,
        "scenario_first_entries_per_preparation": entries,
        "feeding": None if feed is None else {
            **feed, "scenario_yield": trial_eta, "scenario_rate_s_inverse": (
                trial_eta * feed["intermediate_exit_s_inverse"]),
            "scenario_exit_lifetime_s": 1. / feed["intermediate_exit_s_inverse"],
            "profile_ranges": _profile_ranges(yields, near.any(axis=1)),
        },
        "profile": {
            "fractions": fractions.tolist(), "feeding_yields": yields.tolist() if feed else None,
            "nrmse_surface": errors.tolist() if yields.size > 1 else None,
            "nrmse": errors.min(axis=0).tolist(), "minimum": float(optimum),
            "margin": resolution, "ranges": ranges,
        },
    }
    models = {"fit": fitted, "direct_only": split(base, 1.), "cascade_only": split(base, 0.)}
    result["traces"] = {trace["name"]: _trace_result(trace, initial, models) for trace in channels}
    return result
