"""Shared harmonic Golden Rule sums for affine and derivative operators."""

from dataclasses import dataclass
from itertools import product
from math import ceil, erfc, exp, isfinite, pi, prod, sqrt
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._output import report_progress
from .harmonic import (
    _KB_HARTREE_PER_K, _amplitude_array, _fc_overlaps, _fock_states,
    _harmonic_state_count, _real_array, _squared_magnitude,
)
from .spectral_properties import HARTREE_TO_WAVENUMBER, _ATOMIC_TIME_S

_RATE_FACTOR = 2 * pi * HARTREE_TO_WAVENUMBER / _ATOMIC_TIME_S
_TERMS = ("constant", "linear", "interference", "total")


def _shape(value, shape, name, *, complex_allowed=False):
    array = (_amplitude_array if complex_allowed else _real_array)(value, name)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    array = array.copy()
    array.setflags(write=False)
    return array


def _labels(values, size, name):
    if isinstance(values, str):
        raise ValueError(f"{name} must contain {size} distinct nonempty labels")
    values = tuple(values)
    if len(values) != size or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{name} must contain {size} distinct nonempty labels")
    if len(set(values)) != size:
        raise ValueError(f"{name} must contain {size} distinct nonempty labels")
    return values


def _probabilities(values, size, name):
    weights = _shape(values, (size,), name)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError(f"{name} must be nonnegative and sum to one")
    return weights


@dataclass(frozen=True)
class HarmonicPreparation:
    """A Boltzmann distribution or an incoherent mixture of specified levels."""

    temperature_kelvin: float = 0.0
    initial_quanta: ArrayLike | None = None
    weights: ArrayLike | None = None

    def __post_init__(self):
        temperature = float(_shape(self.temperature_kelvin, (), "temperature_kelvin"))
        if temperature < 0:
            raise ValueError("temperature_kelvin must be nonnegative")
        object.__setattr__(self, "temperature_kelvin", temperature)
        if self.initial_quanta is None:
            if self.weights is not None:
                raise ValueError("weights require selected initial_quanta")
            return
        if temperature:
            raise ValueError("choose a Boltzmann distribution or selected initial_quanta")
        states = np.asarray(self.initial_quanta)
        if states.ndim == 1:
            states = states[None, :]
        if states.ndim != 2 or not len(states) or (states.size and states.dtype.kind not in "iu"):
            raise ValueError("initial_quanta must contain integer occupation vectors")
        if np.any(states < 0) or np.any(states >= np.iinfo(np.intp).max):
            raise ValueError("initial_quanta must contain representable nonnegative integers")
        states = states.astype(np.intp, copy=True)
        if self.weights is None and len(states) != 1:
            raise ValueError("selected mixtures require explicit weights")
        weights = _probabilities((1.0,) if self.weights is None else self.weights, len(states), "weights")
        states.setflags(write=False)
        object.__setattr__(self, "initial_quanta", states)
        object.__setattr__(self, "weights", weights)

    def _mean_occupation(self, omega):
        if self.initial_quanta is not None:
            if self.initial_quanta.shape[1] != len(omega):
                raise ValueError("each initial occupation vector must match the channel's initial mode count")
            return self.weights @ self.initial_quanta
        thermal_energy = _KB_HARTREE_PER_K * self.temperature_kelvin
        if not thermal_energy:
            return np.zeros_like(omega)
        with np.errstate(over="ignore", under="ignore"):
            beta_omega = omega / thermal_energy
            return np.exp(-beta_omega) / -np.expm1(-beta_omega)

    def to_dict(self):
        if self.initial_quanta is None:
            return {"kind": "boltzmann", "temperature_kelvin": self.temperature_kelvin}
        return {"kind": "selected", "initial_quanta": self.initial_quanta.tolist(), "weights": self.weights.tolist()}


@dataclass(frozen=True)
class HarmonicBroadening:
    """Normalized mismatch kernel with Gaussian σ or Lorentzian HWHM in cm⁻¹."""

    kind: Literal["gaussian", "lorentzian"]
    width_cm_inverse: float

    def __post_init__(self):
        if self.kind not in ("gaussian", "lorentzian"):
            raise ValueError("kind must be gaussian or lorentzian")
        width = float(_shape(self.width_cm_inverse, (), "width_cm_inverse"))
        if width <= 0:
            raise ValueError("width_cm_inverse must be positive")
        object.__setattr__(self, "width_cm_inverse", width)

    def density_per_cm_inverse(self, mismatch_cm_inverse: ArrayLike):
        """Evaluate the normalized kernel per unit of wavenumber."""
        scaled = np.asarray(mismatch_cm_inverse) / self.width_cm_inverse
        with np.errstate(over="ignore", under="ignore"):
            if self.kind == "gaussian":
                return np.exp(-0.5 * scaled**2) / (self.width_cm_inverse * sqrt(2 * pi))
            return (1 / (1 + scaled**2)) / self.width_cm_inverse / pi

    def _fourier(self, time):
        scaled = self.width_cm_inverse * time
        if self.kind == "gaussian":
            return np.exp(-0.5 * scaled**2)
        return np.exp(-scaled)

    def _residual(self, time):
        scaled = self.width_cm_inverse * time
        fraction = erfc(scaled / sqrt(2)) if self.kind == "gaussian" else exp(-scaled)
        return float(self.density_per_cm_inverse(0) * fraction)

    def to_dict(self):
        return {"kind": self.kind, "width_cm_inverse": self.width_cm_inverse,
                "width_convention": "sigma" if self.kind == "gaussian" else "hwhm"}


@dataclass(frozen=True)
class _LinearOperator:
    """Constant and one-quantum terms in the signed initial mode basis.

    The variable part is offset + sum_j ladder[j] (a_j^dagger + lowering_sign a_j).
    A coordinate operator has lowering_sign=+1. Negative differentiation has
    lowering_sign=-1. The same amplitudes enter explicit and correlation sums.
    """

    constant: NDArray
    offset: NDArray
    ladder: NDArray
    lowering_sign: Literal[-1, 1]


def _combined_strength(constant, linear):
    return np.stack((_squared_magnitude(constant), _squared_magnitude(linear),
                     2 * (constant.conj() * linear).real, _squared_magnitude(constant + linear)), axis=-2)


def _closure(occupation, operator):
    result = _combined_strength(operator.constant, operator.offset)
    variance = (2 * occupation + 1) @ _squared_magnitude(operator.ladder)
    result[[1, 3]] += variance
    if not np.all(np.isfinite(result)):
        raise ValueError("integrated coupling strength exceeds the numerical range")
    return result


def _comparison(error, reference, rtol, atol, weights):
    # Qualify each resolved component and its sum. The signed interference
    # channel uses the same materiality floor as the positive channels.
    materiality = float(np.max(np.abs(reference))) * 1e-10
    tolerance = atol + rtol * np.maximum(np.abs(reference), materiality)
    total_error = error.sum(axis=-1)
    total_reference = reference.sum(axis=-1)
    total_tolerance = atol + rtol * np.maximum(np.abs(total_reference), materiality)
    if weights is not None:
        weighted_tolerance = atol + rtol * np.maximum(np.abs(reference @ weights), materiality)
        if np.any(error @ weights > weighted_tolerance):
            return False
    return bool(np.all(error <= tolerance) and np.all(total_error <= total_tolerance))


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _overlap_levels(states, active, max_states):
    """Downward-closed set for the FC recurrence and each one-quantum insertion."""
    levels = set()
    for state in states:
        neighbors = [state]
        for mode in active:
            raised = state.copy()
            raised[mode] += 1
            neighbors.append(raised)
        for bound in neighbors:
            if prod(int(n) + 1 for n in bound) > max_states:
                raise ValueError("the requested basis exceeds max_overlaps")
            for level in product(*(range(int(n) + 1) for n in bound)):
                levels.add(level)
                if len(levels) > max_states:
                    raise ValueError("the requested basis exceeds max_overlaps")
    return np.array(sorted(levels, key=sum), dtype=np.intp)


def _explicit_rate(channel, preparation, broadening, operator, closure, initial_cutoff, final_cutoff, max_overlaps):
    omega = channel.initial_frequencies_hartree
    modes = omega.size
    constant, offset = operator.constant, operator.offset
    active = np.flatnonzero(np.any(operator.ladder != 0, axis=1))
    final_cutoff = final_cutoff if modes else 0
    final_count = _harmonic_state_count(modes, final_cutoff)
    max_initial = max_overlaps // final_count
    if max_initial < 1:
        raise ValueError("the requested basis exceeds max_overlaps")
    if preparation.initial_quanta is not None:
        populated = preparation.weights > 0
        states = preparation.initial_quanta[populated]
        weights = preparation.weights[populated]
    else:
        thermal_energy = _KB_HARTREE_PER_K * preparation.temperature_kelvin
        initial_cutoff = initial_cutoff if modes and thermal_energy else 0
        if _harmonic_state_count(modes, initial_cutoff) > max_initial:
            raise ValueError("the requested basis exceeds max_overlaps")
        states = _fock_states(modes, initial_cutoff)
        weights = np.ones(1)
        if thermal_energy:
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                log_partition_inverse = np.log(-np.expm1(-omega / thermal_energy)).sum()
                weights = np.exp(log_partition_inverse - (states @ omega) / thermal_energy)
    initial_levels = _overlap_levels(states, active, max_initial)
    final_levels = _fock_states(modes, final_cutoff)
    overlaps = _fc_overlaps(omega, channel.final_frequencies_hartree, channel.rotation, channel.shift_au,
                            initial_levels, final_levels)
    indices = {tuple(state): index for index, state in enumerate(initial_levels)}
    mismatch = (channel.gap_00_hartree + final_levels @ channel.final_frequencies_hartree) * HARTREE_TO_WAVENUMBER
    retained_strength = np.zeros_like(closure)
    density = np.zeros_like(closure)
    for state, weight in zip(states, weights):
        fc = overlaps[indices[tuple(state)]]
        linear = fc[:, None] * offset
        neighbor = state.copy()
        for mode in active:
            number = state[mode]
            neighbor[mode] += 1
            inserted_overlap = sqrt(int(number) + 1) * overlaps[indices[tuple(neighbor)]]
            if number:
                neighbor[mode] -= 2
                inserted_overlap += operator.lowering_sign * sqrt(int(number)) * overlaps[indices[tuple(neighbor)]]
            neighbor[mode] = number
            linear += inserted_overlap[:, None] * operator.ladder[mode]
        strength = weight * _combined_strength(fc[:, None] * constant, linear)
        kernel = broadening.density_per_cm_inverse(mismatch - (state @ omega) * HARTREE_TO_WAVENUMBER)
        retained_strength += strength.sum(axis=0)
        density += np.einsum("f,fks->ks", kernel, strength)
    positive_terms = [0, 1, 3]
    excess = retained_strength[positive_terms] - closure[positive_terms]
    closure_tolerance = 1e-8 * closure[positive_terms] + 1e-12 * closure[3].max()
    if np.any(excess > closure_tolerance):
        raise ValueError("explicit vibrational states exceed the integrated coupling strength")
    omitted = np.maximum(closure - retained_strength, 0)
    omitted[2] = 2 * np.sqrt(omitted[0]) * np.sqrt(omitted[1])
    error = _RATE_FACTOR * broadening.density_per_cm_inverse(0) * omitted
    diagnostics = {
        "accepting_state_window": "total final quanta cutoff",
        "final_max_quanta": final_cutoff,
        "initial_max_quanta": initial_cutoff if preparation.initial_quanta is None else None,
        "initial_level_count": len(states),
        "final_level_count": len(final_levels),
        "maximum_final_excitation_hartree": float(np.max(final_levels @ channel.final_frequencies_hartree)),
        "initial_population_coverage": float(weights.sum()),
        "omitted_rate_bound_s_inverse": error.tolist(),
        "integrated_strength_hartree2": closure.tolist(),
        "retained_strength_hartree2": retained_strength.tolist(),
    }
    return _RATE_FACTOR * density, error, diagnostics


def _matched_hamiltonian_rate(channel, occupation, broadening, operator):
    """Analytic Condon and ± one-quantum sidebands of an unchanged Hamiltonian."""
    omega = channel.initial_frequencies_hartree
    constant = operator.constant
    gap = channel.gap_00_hartree * HARTREE_TO_WAVENUMBER
    kernel = broadening.density_per_cm_inverse
    spacing = HARTREE_TO_WAVENUMBER * omega
    factors = (occupation + 1) * kernel(gap + spacing) + occupation * kernel(gap - spacing)
    result = np.zeros((4, constant.size))
    result[0] = kernel(gap) * _squared_magnitude(constant)
    result[1] = factors @ _squared_magnitude(operator.ladder)
    result[3] = result[0] + result[1]
    return result * _RATE_FACTOR


def _correlation_rate(channel, preparation, occupation, broadening, operator, closure,
                      time_step, time_window, max_time_points, max_projection_states):
    from .isc_correlation import _harmonic_characteristic

    omega = channel.initial_frequencies_hartree
    final = channel.final_frequencies_hartree
    diagnostics = {"integrated_strength_hartree2": closure.tolist()}
    if not np.any(channel.shift_au) and np.array_equal(final[:, None] * channel.rotation, channel.rotation * omega):
        report_progress("Equivalent harmonic surfaces  |  evaluating the origin and sidebands", level=2)
        rate = _matched_hamiltonian_rate(channel, occupation, broadening, operator)
        diagnostics["accepting_state_window"] = "exact origin and sidebands"
        return rate, np.zeros_like(rate), diagnostics
    if not np.any(closure[3]):
        diagnostics["accepting_state_window"] = "all final levels"
        return np.zeros_like(closure), np.zeros_like(closure), diagnostics

    gap = channel.gap_00_hartree * HARTREE_TO_WAVENUMBER
    displacement_energy = 0.5 * final @ (final * channel.shift_au**2)
    if preparation.initial_quanta is None:
        initial_excitation = omega @ occupation + 4 * np.linalg.norm(omega * np.sqrt(occupation * (1 + occupation)))
    else:
        initial_excitation = np.max(preparation.initial_quanta[preparation.weights > 0] @ omega)
    energy_range = HARTREE_TO_WAVENUMBER * (
        4 * max(omega.max(), final.max()) + displacement_energy * 2 + initial_excitation * 2
    )
    recommended_time_step = pi / (abs(gap) + energy_range + 4 * broadening.width_cm_inverse)
    if broadening.kind == "lorentzian":
        recommended_time_step /= 2
    if not isfinite(recommended_time_step) or recommended_time_step <= 0:
        raise ValueError("the correlation time step is outside the numerical range")
    if time_step is None:
        time_step = recommended_time_step
    guard_passed = time_step <= 1.25 * recommended_time_step
    if time_window is None:
        time_window = (7 if broadening.kind == "gaussian" else 28) / broadening.width_cm_inverse
    ratio = time_window / time_step
    if not isfinite(ratio) or ratio > (max_time_points - 1) / 4:
        raise ValueError("correlation refinement exceeds max_time_points")
    half_count = max(1, int(np.ceil(ratio)))
    fine_step = time_step / 2
    points = 4 * half_count + 1
    if points > max_time_points:
        raise ValueError(f"correlation refinement needs {points} samples and exceeds max_time_points")
    time = fine_step * np.arange(points)
    report_progress(f"Evaluating the harmonic correlation  |  {points:,} fine time-grid points", level=2)
    characteristic = _harmonic_characteristic(channel, preparation, operator, time, max_projection_states)
    if not np.allclose(characteristic[0], closure, rtol=1e-8, atol=1e-10 * float(closure[3].max())):
        raise ValueError("the harmonic characteristic does not satisfy coupling closure at zero time")
    integrand = (characteristic * (broadening._fourier(time) * np.exp(-1j * time * gap))[:, None, None]).real

    def integral(samples, step):
        if broadening.kind == "lorentzian":
            # The Lorentzian time envelope has a cusp at zero on the full
            # time axis. One-sided Simpson integration removes the O(h²)
            # endpoint bias of the trapezoidal rule.
            return (_RATE_FACTOR * step / (3 * pi)) * (
                samples[0] + samples[-1] + 4 * np.sum(samples[1:-1:2], axis=0)
                + 2 * np.sum(samples[2:-1:2], axis=0)
            )
        endpoints = 0.5 * (samples[0] + samples[-1])
        return (_RATE_FACTOR * step / pi) * (endpoints + np.sum(samples[1:-1], axis=0))

    fine = integral(integrand, fine_step)
    grid_error = np.abs(fine - integral(integrand[::2], time_step))
    window_change = np.abs(fine - integral(integrand[:2 * half_count + 1], fine_step))
    probe_error = None
    if guard_passed:
        # The two nested grids can share a commensurate alias. Sample an
        # additional incommensurate grid over the original time window.
        probe_step = time_step / sqrt(2)
        probe_count = 2 * ceil(half_count * sqrt(2) / 2) + 1
        probe_time = probe_step * np.arange(probe_count)
        report_progress(f"Checking sampling on an independent grid  |  {probe_count:,} points", level=2)
        probe_trace = _harmonic_characteristic(channel, preparation, operator, probe_time, max_projection_states)
        probe_envelope = broadening._fourier(probe_time) * np.exp(-1j * probe_time * gap)
        probe_integrand = (probe_trace * probe_envelope[:, None, None]).real
        probe_error = np.abs(integral(probe_integrand, probe_step) - fine)
    absolute_strength = closure.copy()
    absolute_strength[2] = 2 * np.sqrt(closure[0]) * np.sqrt(closure[1])
    tail_bound = _RATE_FACTOR * broadening._residual(time[-1]) * absolute_strength
    error = grid_error + window_change + tail_bound
    if probe_error is not None:
        error = np.maximum(error, probe_error + tail_bound)
    diagnostics.update({
        "accepting_state_window": "all final levels",
        "time_step_inverse_cm": fine_step,
        "time_window_inverse_cm": float(time[-1]),
        "time_points": points,
        "sampling_guard_max_coarse_step_inverse_cm": float(1.25 * recommended_time_step),
        "sampling_guard_passed": bool(guard_passed),
        "incommensurate_grid_change_s_inverse": None if probe_error is None else probe_error.tolist(),
        "step_halving_change_s_inverse": grid_error.tolist(),
        "window_doubling_change_s_inverse": window_change.tolist(),
        "analytic_time_tail_bound_s_inverse": tail_bound.tolist(),
    })
    # Roundoff in a strongly off-resonance channel can straddle zero. Expose
    # that scale in the checks and preserve the signed interference entry.
    roundoff = 32 * np.finfo(float).eps * _RATE_FACTOR * broadening.density_per_cm_inverse(0) * absolute_strength
    if np.any(fine[[0, 1, 3]] < -np.maximum(error, roundoff)[[0, 1, 3]]):
        raise ValueError("the correlation quadrature produced a negative rate outside its numerical error")
    fine[[0, 1, 3]] = np.maximum(fine[[0, 1, 3]], 0)
    return fine, np.maximum(error, roundoff), diagnostics


def _run_rate(
    channel, preparation, broadening, operator, *, method, initial_max_quanta, final_max_quanta,
    max_overlaps, time_step_inverse_cm, time_window_inverse_cm, max_time_points, max_projection_states,
    convergence_rtol, convergence_atol_s_inverse, component_weights=None,
):
    if method not in ("correlation", "explicit"):
        raise ValueError("method must be correlation or explicit")
    rtol = float(_shape(convergence_rtol, (), "convergence_rtol"))
    atol = float(_shape(convergence_atol_s_inverse, (), "convergence_atol_s_inverse"))
    if rtol <= 0 or atol < 0:
        raise ValueError("convergence_rtol must be positive and convergence_atol_s_inverse nonnegative")
    omega = channel.initial_frequencies_hartree
    occupation = preparation._mean_occupation(omega)
    closure = _closure(occupation, operator)
    if method == "explicit":
        report_progress("Summing explicit vibrational states under the supplied cutoffs", level=2)
        rate, error, diagnostics = _explicit_rate(
            channel, preparation, broadening, operator, closure,
            _integer(initial_max_quanta, "initial_max_quanta"), _integer(final_max_quanta, "final_max_quanta"),
            _integer(max_overlaps, "max_overlaps", 1),
        )
    else:
        for name, value in (("time_step_inverse_cm", time_step_inverse_cm), ("time_window_inverse_cm", time_window_inverse_cm)):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        rate, error, diagnostics = _correlation_rate(
            channel, preparation, occupation, broadening, operator, closure, time_step_inverse_cm, time_window_inverse_cm,
            _integer(max_time_points, "max_time_points", 5), _integer(max_projection_states, "max_projection_states", 1),
        )
    if not np.all(np.isfinite(rate)) or not np.all(np.isfinite(error)):
        raise ValueError("the rate or its error estimate exceeds the numerical range")
    diagnostics.update(term_order=list(_TERMS), convergence_error_s_inverse=error.tolist(),
                       convergence_rtol=rtol, convergence_atol_s_inverse=atol)
    rate.setflags(write=False)
    converged = diagnostics.get("sampling_guard_passed", True) and _comparison(
        error, rate, rtol, atol, component_weights,
    )
    return rate, converged, diagnostics
