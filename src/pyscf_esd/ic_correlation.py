"""Exponentially tilted Gaussian correlation for a positive harmonic IC measure."""

from math import ceil, erfc, exp, expm1, isfinite, log, pi, sqrt

import numpy as np

from ._harmonic_golden_rule import _RATE_FACTOR
from .harmonic import _fc_parameters
from .isc_correlation import _FockProjection, _harmonic_characteristic, _operator_polynomial
from .spectral_properties import HARTREE_TO_WAVENUMBER


_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny
_COVARIANCE_LIMIT = 0.85


class _TiltedMeasure:
    """The moment and Gaussian peak scale at a real tilt, both in log units."""

    def __init__(self, channel, preparation, operator, width, closure, max_projection_states):
        self.channel = channel
        self.preparation = preparation
        self.operator = operator
        self.width = width
        self.target = -channel.gap_00_hartree * HARTREE_TO_WAVENUMBER
        self.max_projection_states = max_projection_states
        omega = channel.initial_frequencies_hartree
        final = channel.final_frequencies_hartree
        self.origin, self.linear, self.quadratic = _fc_parameters(omega, final, channel.rotation, channel.shift_au)
        self.energy = final * HARTREE_TO_WAVENUMBER
        self.modes = len(final)
        self.final_quadratic = self.quadratic[self.modes:, self.modes:]
        if preparation.initial_quanta is None:
            self.states = np.zeros((1, self.modes), dtype=np.intp)
            self.weights = np.ones(1)
        else:
            active = preparation.weights > 0
            self.states = preparation.initial_quanta[active]
            self.weights = preparation.weights[active]
        self.initial_energies = HARTREE_TO_WAVENUMBER * (self.states @ omega)
        self.moments = {0.: log(closure)}

    def _tilted_covariance(self, eta):
        half = np.exp(0.5 * eta * self.energy)
        matrix = (half[:, None] * self.final_quadratic) * half[None, :]
        eigenvalues = np.linalg.eigvalsh(matrix)
        return half, matrix, eigenvalues

    def limit(self):
        """Bound amplitudes and keep the final Bargmann contraction uniformly stable."""
        high = min(
            24 / self.energy.max(), self.target / self.width**2,
            600 / max(self.target, self.initial_energies.max()),
        )

        def admissible(eta):
            half, _, eigenvalues = self._tilted_covariance(eta)
            radius = np.max(abs(eigenvalues))
            # Real-time phases only multiply the tilted matrix by diagonal
            # unitaries. Bound the inverse and the exponent before continuation.
            minimum_log_weight = log(self.weights.min()) + 2 * log(self.origin) - eta * self.initial_energies.max()
            source = half * self.linear[self.modes:]
            return (radius <= _COVARIANCE_LIMIT and minimum_log_weight >= -550
                    and source @ source <= (1 - radius) * min(550, minimum_log_weight + 680))

        if admissible(high):
            return high
        low = 0.
        if not admissible(low):
            return low
        for _ in range(16):
            midpoint = (low + high) / 2
            if admissible(midpoint):
                low = midpoint
            else:
                high = midpoint
        return low

    def characteristic(self, time, eta):
        return _harmonic_characteristic(
            self.channel, self.preparation, self.operator, time + 1j * eta, self.max_projection_states,
        )[:, 3, 0]

    def objective(self, eta):
        if eta not in self.moments:
            zero = self.characteristic(np.zeros(1), eta)[0]
            if zero.real < _TINY or abs(zero.imag) > 1e-10 * zero.real:
                raise ValueError("the tilted IC measure has invalid zero-time strength")
            # All final excitations are nonnegative, including with rotated
            # modes. The initial excitation gives a lower bound on support.
            lower = self.moments[0.] - eta * self.initial_energies.max()
            moment = log(zero.real)
            if moment < lower - 1e-8:
                raise ValueError("the tilted IC moment is inconsistent with the unweighted strength")
            self.moments[eta] = moment
        return self.moments[eta] - eta * self.target + 0.5 * (eta * self.width)**2

    def roundoff(self, eta):
        """Estimate numerical arithmetic error using an absolute polynomial majorant."""
        half, matrix, eigenvalues = self._tilted_covariance(eta)
        inverse_bound = 1 / (1 - np.max(abs(eigenvalues)))
        source = half * self.linear[self.modes:]
        normalizer = (
            2 * log(self.origin) - 0.5 * np.log1p(-eigenvalues**2).sum()
            + source @ np.linalg.solve(np.eye(self.modes) - matrix, source)
        )
        _, intercept, initial_slope, final_slope = _operator_polynomial(
            self.linear, self.quadratic, self.channel.initial_frequencies_hartree, self.operator,
        )
        slope_norm = np.linalg.norm(half * final_slope[:, 0])
        source_norm = np.linalg.norm(source)
        left = abs(intercept[0]) + slope_norm * source_norm * inverse_bound
        variance = slope_norm**2 * inverse_bound
        maximum_work = 1
        majorant = 0.
        for state, weight, energy in zip(self.states, self.weights, self.initial_energies):
            polynomial = left**2 + variance
            if state.any():
                projection = _FockProjection(state, self.max_projection_states)
                indices = projection.occupied
                norms = np.linalg.norm(half[:, None] * self.quadratic[self.modes:, indices], axis=0)
                cross_q = inverse_bound * np.outer(norms, norms)
                same_q = np.abs(self.quadratic[np.ix_(indices, indices)]) + cross_q
                pair_q = np.block([[same_q, cross_q], [cross_q, same_q]])
                single_l = np.abs(self.linear[indices]) + norms * source_norm * inverse_bound
                cross_slope = norms * slope_norm * inverse_bound
                same_slope = np.abs(initial_slope[indices, 0]) + cross_slope
                left_coeff = np.r_[same_slope, cross_slope]
                right_coeff = np.r_[cross_slope, same_slope]
                polynomial = projection.polynomial(
                    np.tile(single_l, 2)[None, :], pair_q[None, :, :], np.zeros(1),
                    np.array([[left]], dtype=complex), np.array([[left]], dtype=complex), np.array([[variance]]),
                    left_coeff[None, :, None], right_coeff[None, :, None],
                )[0, 3, 0].real
                maximum_work = max(maximum_work, len(projection.recurrence) + len(projection.second_order))
            if polynomial:
                # The Gaussian prefactor here is the all-final-level moment
                # of the vacuum overlap. Its modulus is maximal at real time zero.
                majorant += exp(log(weight) + log(polynomial) + normalizer - eta * energy - self.moments[eta])
        arithmetic = (self.modes + maximum_work + len(self.states)) * inverse_bound**2
        arithmetic *= 1 + source_norm**2 * inverse_bound
        return 64 * _EPS * arithmetic * max(1., majorant)


def _optimal_tilt(measure, limit):
    """Minimize the convex log peak scale inside an interval with room for alias bounds."""
    points = np.r_[0., limit * 2.**np.arange(-8, 0), 0.8 * limit]
    index = int(np.argmin([measure.objective(float(eta)) for eta in points]))
    if not index:
        return 0.
    low, high = points[index - 1], points[min(index + 1, len(points) - 1)]
    for _ in range(9):
        first, second = (2 * low + high) / 3, (low + 2 * high) / 3
        if measure.objective(first) <= measure.objective(second):
            high = second
        else:
            low = first
    return min((points[index], (low + high) / 2), key=measure.objective)


def _sampling_bounds(measure, eta, limit, objective):
    """Use positive Gaussian convolution tails at displaced spectral replicas."""
    # For a spectral replica at target +/- k*period, change the tilt again.
    # The peak kernel bounds its positive convolution, giving a geometric sum.
    required = log(4e9)
    candidates_below = [0., 0.5 * eta]
    candidates_above = [eta + scale * (limit - eta) for scale in (0.125, 0.25, 0.5, 1.)]

    def best(candidates):
        pairs = [(abs(eta - other), measure.objective(other) - objective) for other in candidates]
        return min(pairs, key=lambda pair: (required + max(0., pair[1])) / pair[0])

    bounds = best(candidates_below), best(candidates_above)
    coarse_step = 2 * pi / max((required + max(0., difference)) / distance for distance, difference in bounds)
    return coarse_step, bounds


def _quadrature(measure, eta, coarse_step, window, max_points, bounds, roundoff):
    ratio = window / coarse_step
    if not isfinite(ratio) or ratio > (max_points - 1) / 4:
        return None
    count = max(1, ceil(ratio))
    points = 4 * count + 1
    if points > max_points:
        return None
    width = measure.width
    # The Gaussian identity pairs exp(eta * y) with the shifted target.
    # The inverse exponential and the zero-time strength are restored in log units.
    target = measure.target - eta * width**2
    normalization = exp(measure.moments[eta])

    def signal(step, size):
        times = step * np.arange(size)
        characteristic = measure.characteristic(times, eta) / normalization
        if np.max(abs(characteristic)) > 1 + roundoff:
            raise ValueError("the tilted IC characteristic violates its positive-measure bound")
        envelope = np.exp(-0.5 * (width * times)**2 + 1j * target * times)
        return (characteristic * envelope).real

    def integral(samples, step):
        return width * step * sqrt(2 / pi) * (0.5 * (samples[0] + samples[-1]) + samples[1:-1].sum())

    fine_step = coarse_step / 2
    probe_step = coarse_step / sqrt(2)
    probe_points = 2 * ceil(count / sqrt(2)) + 1
    samples = signal(fine_step, points)
    fine = integral(samples, fine_step)
    grid = abs(fine - integral(samples[::2], coarse_step))
    duration = (points - 1) * fine_step
    window_change = abs(fine - integral(samples[:2 * count + 1], fine_step))
    probe = abs(fine - integral(signal(probe_step, probe_points), probe_step))
    period = 2 * pi / fine_step
    alias = sum(
        max(_TINY, exp(difference - distance * period)) / -expm1(-distance * period)
        for distance, difference in bounds
    )
    scaled_time = duration * width
    tail = erfc(scaled_time / sqrt(2)) + fine_step * width / sqrt(2 * pi) * exp(-0.5 * scaled_time**2)
    error = max(grid + window_change, probe) + alias + tail + roundoff
    details = {
        "time_step_inverse_cm": fine_step,
        "time_window_inverse_cm": duration,
        "time_points": points,
        "incommensurate_grid_change_s_inverse": probe,
        "step_halving_change_s_inverse": grid,
        "window_doubling_change_s_inverse": window_change,
        "analytic_time_tail_bound_s_inverse": tail,
        "tilted_sampling_alias_bound_s_inverse": alias,
        "tilted_roundoff_estimate_s_inverse": roundoff,
    }
    return fine, error, details


def _tilted_ic_rate(
    channel, preparation, broadening, operator, rate, diagnostics, *,
    time_step, time_window, max_time_points, max_projection_states,
):
    """Return a better qualified Gaussian IC integration when a finite tilt is available."""
    if (broadening.kind != "gaussian" or preparation.temperature_kelvin or channel.gap_00_hartree >= 0
            or not diagnostics.get("sampling_guard_passed", False)):
        return None
    original_error = diagnostics["convergence_error_s_inverse"]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            measure = _TiltedMeasure(
                channel, preparation, operator, broadening.width_cm_inverse,
                diagnostics["integrated_strength_hartree2"], max_projection_states,
            )
            limit = measure.limit()
            if not limit:
                return None
            eta = _optimal_tilt(measure, limit)
            objective = measure.objective(eta)
            if objective > measure.objective(0.) - log(4):
                return None
            log_scale = log(_RATE_FACTOR) - log(sqrt(2 * pi) * measure.width) + objective
            if not -600 < log_scale < 600 or not -600 < measure.moments[eta] < 600:
                return None
            scale = exp(log_scale)
            recommended_step, bounds = _sampling_bounds(measure, eta, limit, objective)
            coarse_step = recommended_step if time_step is None else time_step
            if coarse_step > recommended_step:
                return None
            roundoff = measure.roundoff(eta)
            if not isfinite(roundoff) or roundoff > 1e-4:
                return None
            window = 7 / measure.width if time_window is None else time_window
            result = _quadrature(measure, eta, coarse_step, window, max_time_points, bounds, roundoff)
            if result is None:
                return None
            fine, error, details = result
            value = scale * fine
            absolute_error = scale * error
            tolerance = diagnostics["convergence_atol_s_inverse"] + diagnostics["convergence_rtol"] * value
            if (not 0 < fine <= 1 + error or not 0 < value
                    or not absolute_error < original_error or absolute_error > tolerance
                    or abs(value - rate) > original_error + absolute_error):
                return None
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return None

    details = {key: scale * value if key.endswith("_s_inverse") else value for key, value in details.items()}
    details.update({
        "convergence_error_s_inverse": absolute_error,
        "sampling_guard_max_coarse_step_inverse_cm": recommended_step,
        "gaussian_tilt_inverse_cm": eta,
        "untilted_rate_s_inverse": rate,
        "untilted_convergence_error_s_inverse": original_error,
    })
    return value, details
