"""First-order population kinetics from a prepared graph of rates."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from math import exp, frexp, fsum, ldexp
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


_Vector = NDArray[np.float64]
_Mask = NDArray[np.bool_]
_StateVector = Mapping[str, float] | ArrayLike
_INITIAL_ATOL = 1e-12
_PROBABILITY_ATOL = 1e-12


def _label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _nonnegative_scalar(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _real_array(values: ArrayLike, name: str) -> _Vector:
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class Transition:
    """A named state-to-state event with a rate in inverse seconds.

    A target of None removes population from the network. An event with the same
    source and target contributes to event counts and leaves populations unchanged.
    The kind "radiative" emits one photon per event and can specify a photon band.
    Other nonempty kind labels carry no photon.
    """

    source: str
    target: str | None
    rate_s: float
    kind: str
    photon_band: str | None = None

    def __post_init__(self) -> None:
        _label(self.source, "source")
        if self.target is not None:
            _label(self.target, "target")
        _label(self.kind, "kind")
        object.__setattr__(self, "rate_s", _nonnegative_scalar(self.rate_s, "rate_s"))
        if self.photon_band is not None:
            _label(self.photon_band, "photon_band")
            if self.kind != "radiative":
                raise ValueError("photon_band requires a radiative transition")


def _step_kernels(
    jumps: _Vector,
    clock: float,
    time: float,
    event_weights: _Vector | None = None,
) -> tuple[_Vector, _Vector | None]:
    """Uniformize a short step, then double to the requested time."""
    time_fraction, time_exponent = frexp(time)
    clock_fraction, clock_exponent = frexp(clock)
    fraction, exponent = frexp(time_fraction * clock_fraction)
    exponent += time_exponent + clock_exponent
    doublings = max(0, exponent) if fraction else 0
    mean = ldexp(fraction, exponent - doublings)

    weighted_power = exp(-mean) * np.eye(len(jumps))
    kernel = weighted_power.copy()
    if event_weights is not None:
        weighted_visits = np.zeros_like(jumps)
        visits = np.zeros_like(jumps)
    else:
        visits = None

    # For a Poisson mean <= 1, 20 terms bound the omitted probability and
    # the omitted scaled visit counts below double-precision roundoff.
    for order in range(1, 20):
        weight = mean / order
        if visits is not None:
            weighted_visits = weight * (weighted_visits + event_weights[:, None] * weighted_power)
            visits += weighted_visits
        weighted_power = weight * (jumps @ weighted_power)
        kernel += weighted_power

    column_sums = kernel.sum(axis=0)
    kernel /= column_sums
    if visits is not None:
        visits /= column_sums
    for _ in range(doublings):
        if visits is not None:
            visits += visits @ kernel
        kernel = kernel @ kernel
        kernel /= kernel.sum(axis=0)
    return kernel, visits


def _unit_interval(probability: float) -> float:
    if not -_PROBABILITY_ATOL <= probability <= 1. + _PROBABILITY_ATOL:
        raise FloatingPointError("first-hit probability is outside [0, 1]")
    return float(np.clip(probability, 0., 1.))


def _transient_visits(rates: _Vector, escape: _Vector, source: _Vector) -> _Vector:
    """Solve the integrated balance equations for a transient subnetwork.

    Each elimination adds the paths through the eliminated state. Recomputing
    the exit rates from off-diagonal paths and escape avoids losing weak escape
    by subtracting two large cycling rates.
    """
    rates, escape, source = rates.copy(), escape.copy(), source.copy()
    exits = np.empty(source.size)
    for state in range(source.size):
        remaining = slice(state + 1, None)
        outgoing = rates[remaining, state]
        incoming = rates[state, remaining]
        exits[state] = escape[state] + outgoing.sum()
        if exits[state] <= 0:
            raise FloatingPointError("transient network lost its escape rates")
        branching = outgoing / exits[state]
        indirect = branching[:, None] * incoming
        np.fill_diagonal(indirect, 0.)
        rates[remaining, remaining] += indirect
        escape[remaining] += (escape[state] / exits[state]) * incoming
        source[remaining] += branching * source[state]

    visits = np.empty_like(source)
    for state in reversed(range(source.size)):
        remaining = slice(state + 1, None)
        visits[state] = (source[state] + rates[state, remaining] @ visits[remaining]) / exits[state]
    if not np.all(np.isfinite(visits)):
        raise FloatingPointError("finite event counts exceed the numerical range")
    return visits


class AntennaKinetics:
    """A directed network of first-order rates supplied in inverse seconds."""

    def __init__(self, states: Iterable[str], transitions: Iterable[Transition]) -> None:
        if isinstance(states, str):
            raise TypeError("states must be an iterable of state names")
        self._states = tuple(states)
        for state in self._states:
            _label(state, "state")
        if not self._states or len(self._states) != len(set(self._states)):
            raise ValueError("states must be nonempty and unique")
        self._indices = {state: index for index, state in enumerate(self._states)}
        self._transitions = tuple(transitions)

        size = len(self._states)
        sources = []
        rates = []
        self._rates = np.zeros((size, size))
        self._sink_rates = np.zeros(size)
        self._event_scale = np.zeros(size)
        with np.errstate(over="ignore"):
            for transition in self._transitions:
                if not isinstance(transition, Transition):
                    raise TypeError("transitions must contain Transition instances")
                source = self._index(transition.source)
                rate = transition.rate_s
                sources.append(source)
                rates.append(rate)
                self._event_scale[source] = max(self._event_scale[source], rate)
                if transition.target is None:
                    self._sink_rates[source] += rate
                else:
                    target = self._index(transition.target)
                    if target != source:
                        self._rates[target, source] += rate

            exits = self._rates.sum(axis=0) + self._sink_rates
        if not np.all(np.isfinite(exits)):
            raise ValueError("total state exit rates must be finite")
        self._sources = np.asarray(sources, dtype=int)
        self._transition_rates = np.asarray(rates, dtype=float)
        self._generator = self._rates.copy()
        np.fill_diagonal(self._generator, -exits)

    @property
    def states(self) -> tuple[str, ...]:
        """State names in the order used for population vectors."""
        return self._states

    @property
    def transitions(self) -> tuple[Transition, ...]:
        """Transitions in the order used for integrated event counts."""
        return self._transitions

    @property
    def generator(self) -> _Vector:
        """Column generator Q with dP/dt = Q P for P a column vector."""
        return self._generator.copy()

    def _index(self, state: str) -> int:
        try:
            return self._indices[state]
        except KeyError as exc:
            raise ValueError(f"unknown state: {state!r}") from exc

    def _state_mask(self, states: str | Iterable[str]) -> _Mask:
        names = (states,) if isinstance(states, str) else states
        mask = np.zeros(len(self.states), dtype=bool)
        mask[[self._index(state) for state in names]] = True
        return mask

    def _state_vector(self, values: _StateVector, name: str) -> _Vector:
        if isinstance(values, Mapping):
            for state in values:
                self._index(state)
            values = [values.get(state, 0.) for state in self.states]
        vector = _real_array(values, name)
        if vector.shape != (len(self.states),):
            raise ValueError(f"{name} must have one value per state")
        return vector

    def _initial(self, initial: _StateVector) -> _Vector:
        vector = self._state_vector(initial, "initial population")
        total = float(vector.sum())
        if np.any(vector < 0) or abs(total - 1.) > _INITIAL_ATOL:
            raise ValueError("initial population must be nonnegative and sum to one")
        return vector / total

    @cached_property
    def _reachable(self) -> _Mask:
        """Reachability by positive-rate paths, with the same orientation as Q."""
        reachable = self._rates > 0
        np.fill_diagonal(reachable, True)
        for state in range(len(self.states)):
            reachable |= reachable[:, state, None] & reachable[None, state, :]
        return reachable

    def _integrate_transient(self, transient: _Mask, initial: _Vector) -> _Vector:
        scale = self._event_scale[transient]
        rates = self._rates[np.ix_(transient, transient)] / scale
        escape = (self._rates[np.ix_(~transient, transient)].sum(axis=0)
                  + self._sink_rates[transient]) / scale
        return _transient_visits(rates, escape, initial[transient])

    def _jump_matrix(
        self,
        absorbing: _Mask | None = None,
        count_events: bool = False,
    ) -> tuple[_Vector, float]:
        # One internal bookkeeping state receives every external loss.
        size = len(self.states)
        jumps = np.eye(size + 1)
        rates = np.vstack((self._rates, self._sink_rates))
        if absorbing is not None:
            rates[:, absorbing] = 0.
        exits = rates.sum(axis=0)
        clock = float(exits.max())
        if count_events:
            clock = max(clock, float(self._event_scale.max()))
        if clock:
            jumps[:, :size] = rates / clock
            np.fill_diagonal(jumps[:size, :size], (clock - exits) / clock)
        return jumps, clock

    def _propagate(
        self,
        initial: _Vector,
        times: _Vector,
        absorbing: _Mask | None = None,
    ) -> _Vector:
        unique_times, order = np.unique(times, return_inverse=True)
        jumps, clock = self._jump_matrix(absorbing)
        if not clock:
            return np.repeat(initial[None, :], times.size, axis=0)

        size = len(self.states)
        populations = np.empty((unique_times.size, size))
        for index, time in enumerate(unique_times):
            kernel, _visits = _step_kernels(jumps, clock, time)
            populations[index] = kernel[:size, :size] @ initial
        return populations[order]

    def populations(self, times_s: ArrayLike, initial: _StateVector) -> _Vector:
        """Return populations at elapsed times in seconds, in the supplied order.

        Each row corresponds to one time and each column to one network state.
        Population sent to None is omitted from the rows.
        """
        times = np.atleast_1d(_real_array(times_s, "observation times"))
        if times.ndim != 1 or np.any(times < 0):
            raise ValueError("observation times must be a one-dimensional array of nonnegative values")
        return self._propagate(self._initial(initial), times)

    def integrated_events(self, initial: _StateVector, horizon_s: float | None = None) -> _Vector:
        """Return expected event counts per absorbed photon in transition order.

        The window starts at zero. A horizon of None integrates over all time.
        Positive-rate events within reachable closed classes have infinite counts.
        """
        vector = self._initial(initial)
        visits = np.zeros(len(self.states))
        if horizon_s is None:
            occupied = np.any(self._reachable[:, vector > 0], axis=1)
            can_leave_class = np.any(self._reachable & ~self._reachable.T, axis=0)
            can_escape = np.any(self._reachable[self._sink_rates > 0], axis=0)
            recurrent = occupied & ~can_leave_class & ~can_escape
            transient = occupied & ~recurrent
            visits[recurrent] = np.inf
            visits[transient] = self._integrate_transient(transient, vector)
        else:
            horizon = _nonnegative_scalar(horizon_s, "horizon_s")
            jumps, clock = self._jump_matrix(count_events=True)
            if clock and horizon:
                weights = np.r_[self._event_scale / clock, 0.]
                _kernel, visit_kernel = _step_kernels(jumps, clock, horizon, weights)
                visits = visit_kernel[:-1, :-1] @ vector
                if not np.all(np.isfinite(visits)):
                    raise FloatingPointError("finite event counts exceed the numerical range")

        counts = np.zeros(len(self.transitions))
        positive = self._transition_rates > 0
        origin = self._sources[positive]
        counts[positive] = visits[origin] * (self._transition_rates[positive] / self._event_scale[origin])
        return counts

    def first_hit_probability(
        self,
        targets: str | Iterable[str],
        initial: _StateVector,
        horizon_s: float | None = None,
    ) -> float:
        """Return the probability of ever reaching any target within the window.

        Initial population on any target counts as a hit at time zero.
        """
        entries = self.first_entry_probabilities(targets, initial, horizon_s)
        return _unit_interval(fsum(entries.values()))

    def first_entry_probabilities(
        self,
        targets: str | Iterable[str],
        initial: _StateVector,
        horizon_s: float | None = None,
    ) -> dict[str, float]:
        """Return unconditional first-entry probabilities for competing targets.

        Keys follow network state order. Initial population on a target counts
        at time zero. The first target reached absorbs the excitation in this
        calculation. A horizon of None includes entries at any elapsed time.
        """
        hits = self._state_mask(targets)
        vector = self._initial(initial)
        horizon = None if horizon_s is None else _nonnegative_scalar(horizon_s, "horizon_s")
        if not np.any(hits):
            return {}

        if horizon is None:
            can_hit = np.any(self._reachable[hits], axis=0) & ~hits
            transient = can_hit & (vector > 0)
            frontier = np.flatnonzero(transient)
            while frontier.size:
                reached = np.any(self._rates[:, frontier] > 0., axis=1)
                new_states = reached & can_hit & ~transient
                transient |= new_states
                frontier = np.flatnonzero(new_states)
            visits = self._integrate_transient(transient, vector)
            entry = self._rates[np.ix_(hits, transient)] / self._event_scale[transient]
            probabilities = vector[hits] + entry @ visits
        else:
            populations = self._propagate(vector, np.array([horizon]), absorbing=hits)
            probabilities = populations[0, hits]

        _unit_interval(fsum(probabilities))
        return {
            self.states[index]: _unit_interval(probability)
            for index, probability in zip(np.flatnonzero(hits), probabilities)
        }

    def _radiative_mask(self, photon_band: str | None) -> _Mask:
        if photon_band is not None:
            _label(photon_band, "photon_band")
        return np.array([
            transition.kind == "radiative" and (photon_band is None or transition.photon_band == photon_band)
            for transition in self.transitions
        ], dtype=bool)

    def photon_yield(
        self,
        initial: _StateVector,
        photon_band: str | None = None,
        horizon_s: float | None = None,
    ) -> float:
        """Return photons emitted per initial excitation in the selected band.

        With photon_band=None, include all radiative events. Initializing on an
        emissive level gives the yield conditional on directly exciting that level.
        """
        selected = self._radiative_mask(photon_band)
        return float(self.integrated_events(initial, horizon_s)[selected].sum())

    def transient_absorption(
        self,
        times_s: ArrayLike,
        initial: _StateVector,
        coefficients: _StateVector,
    ) -> _Vector:
        """Return a signed population-weighted TAS trace in the coefficient units."""
        weights = self._state_vector(coefficients, "transient absorption coefficients")
        return self.populations(times_s, initial) @ weights

    def photoluminescence(
        self,
        times_s: ArrayLike,
        initial: _StateVector,
        photon_band: str | None = None,
        states: str | Iterable[str] | None = None,
    ) -> _Vector:
        """Return instantaneous photons per second per initial excitation.

        Filters select the emission band and the source states of photon events.
        """
        selected = self._radiative_mask(photon_band)
        if states is not None:
            selected &= self._state_mask(states)[self._sources]
        rates = np.bincount(self._sources[selected], weights=self._transition_rates[selected],
                            minlength=len(self.states))
        return self.populations(times_s, initial) @ rates
