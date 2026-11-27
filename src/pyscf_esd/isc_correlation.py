"""Bargmann correlation traces and selected-level projections for harmonic Golden Rule rates."""

from itertools import product
from math import log, prod, sqrt

import numpy as np

from .harmonic import _KB_HARTREE_PER_K, _fc_parameters, _squared_magnitude
from .spectral_properties import HARTREE_TO_WAVENUMBER
from .thermal_separable import _bargmann_log_determinant


def _operator_polynomial(linear, quadratic, omega, operator):
    modes = len(omega)
    ladder = operator.ladder
    intercept = operator.offset + linear[:modes] @ ladder
    # The raising term differentiates the initial generating variable, and
    # the lowering term multiplies it by z_i with the operator's sign.
    initial = (quadratic[:modes, :modes] + operator.lowering_sign * np.eye(modes)) @ ladder
    final = quadratic[modes:, :modes] @ ladder
    return operator.constant, intercept, initial, final


def _strength_polynomial(constant, left, right, covariance):
    return np.stack((
        np.broadcast_to(_squared_magnitude(constant), left.shape),
        left * right + covariance,
        left * constant.conj() + constant * right,
        (constant + left) * (constant.conj() + right) + covariance,
    ), axis=1)


def _activity_batches(time, energy, log_activity, linear, quadratic):
    """Yield shared Gaussian matrices for a bounded chunk of the time grid."""
    batch_size = max(1, 2**18 // quadratic.size)
    identity = np.eye(len(energy))
    for start in range(0, len(time), batch_size):
        indices = slice(start, start + batch_size)
        half = np.exp(0.5 * (log_activity - 1j * time[indices, None] * energy))
        matrix = (half[:, :, None] * quadratic) * half[:, None, :]
        prefactor = np.exp(-0.5 * _bargmann_log_determinant(matrix))
        yield indices, half, half * linear, identity - matrix, identity + matrix, prefactor


def _thermal_characteristic(time, energy, log_activity, log_weight, linear, quadratic, constant, intercept, slope):
    """Thermally sum constant, linear and cross terms with shared determinant and solves."""
    result = np.empty((len(time), 4, len(constant)), dtype=complex)
    for indices, half, source, minus, plus, prefactor in _activity_batches(
        time, energy, log_activity, linear, quadratic,
    ):
        right_slope = half[..., None] * slope.conj()
        solved = np.linalg.solve(minus, np.concatenate((source[..., None], right_slope), axis=-1))
        mean = solved[..., 0]
        cross = 0.5 * (solved[..., 1:] + np.linalg.solve(plus, right_slope))
        left_slope = half[..., None] * slope
        left = intercept + np.einsum("bks,bk->bs", left_slope, mean)
        right = intercept.conj() + np.einsum("bks,bk->bs", right_slope, mean)
        covariance = np.einsum("bks,bks->bs", left_slope, cross)
        polynomial = _strength_polynomial(constant, left, right, covariance)
        factor = prefactor * np.exp(log_weight + np.einsum("bk,bk->b", source, mean))
        result[indices] = factor[:, None, None] * polynomial
    return result


class _FockProjection:
    """Normalized Gaussian coefficients on a selected product of number states."""

    def __init__(self, quanta, max_states):
        self.occupied = np.flatnonzero(quanta)
        occupation = tuple(int(level) for level in quanta[self.occupied])
        target = occupation + occupation
        if prod(level + 1 for level in target) > max_states:
            raise ValueError("selected initial occupation exceeds max_projection_states")
        levels = list(product(*(range(level + 1) for level in target)))
        indices = {level: index for index, level in enumerate(levels)}
        self.recurrence = []
        for level in levels[1:]:
            state = list(level)
            first = next(mode for mode, number in enumerate(state) if number)
            state[first] -= 1
            parent = indices[tuple(state)]
            terms = []
            for mode, number in enumerate(state):
                if number:
                    state[mode] -= 1
                    terms.append((mode, indices[tuple(state)], sqrt(number)))
                    state[mode] += 1
            self.recurrence.append((first, parent, sqrt(level[first]), terms))
        self.first_order = []
        self.second_order = []
        for i, number_i in enumerate(target):
            state = list(target)
            state[i] -= 1
            self.first_order.append((indices[tuple(state)], sqrt(number_i)))
            for j, number_j in enumerate(state):
                if number_j:
                    state[j] -= 1
                    self.second_order.append((i, j, indices[tuple(state)], sqrt(number_i * number_j)))
                    state[j] += 1

    def polynomial(self, linear, quadratic, constant, left, right, covariance, left_slopes, right_slopes):
        """Extract the target coefficient of the affine-operator product."""
        gaussian = np.empty((len(self.recurrence) + 1, len(linear)), dtype=complex)
        gaussian[0] = 1
        for index, (first, parent, divisor, terms) in enumerate(self.recurrence, 1):
            value = linear[:, first] * gaussian[parent]
            for mode, grandparent, scale in terms:
                value += scale * quadratic[:, first, mode] * gaussian[grandparent]
            gaussian[index] = value / divisor

        first = np.stack([scale * gaussian[index] for index, scale in self.first_order], axis=1)
        left_term = np.einsum("bk,bks->bs", first, left_slopes)
        right_term = np.einsum("bk,bks->bs", first, right_slopes)
        strength = gaussian[-1, :, None, None] * _strength_polynomial(constant, left, right, covariance)
        strength[:, 1] += left * right_term + right * left_term
        strength[:, 2] += left_term * constant.conj() + constant * right_term
        quadratic_term = np.zeros_like(left)
        for i, j, index, scale in self.second_order:
            quadratic_term += (scale * gaussian[index, :, None]) * left_slopes[:, i] * right_slopes[:, j]
        strength[:, 1] += quadratic_term
        strength[:, 3] += (constant + left) * right_term + (constant.conj() + right) * left_term + quadratic_term
        return strength


def _projected_characteristic(time, channel, omega, linear, quadratic, origin, polynomial, states, weights, max_states):
    """Contract the final Fock indices and extract occupied initial indices."""
    modes = len(omega)
    energy = HARTREE_TO_WAVENUMBER * channel.final_frequencies_hartree
    constant, intercept, initial_slope, final_slope = polynomial
    result = np.zeros((len(time), 4, len(constant)), dtype=complex)
    for state, weight in zip(states, weights):
        if not weight:
            continue
        if not state.any():
            result += _thermal_characteristic(
                time, energy, np.zeros(modes), log(weight) + 2 * log(origin),
                linear[modes:], quadratic[modes:, modes:], constant, intercept, final_slope,
            )
            continue
        projection = _FockProjection(state, max_states)
        occupied = projection.occupied
        k = len(occupied)
        initial_quadratic = quadratic[np.ix_(occupied, occupied)]
        final_cross = quadratic[modes:, occupied]
        initial_energy = HARTREE_TO_WAVENUMBER * (state @ omega)
        for indices, half, source, minus, plus, prefactor in _activity_batches(
            time, energy, np.zeros(modes), linear[modes:], quadratic[modes:, modes:],
        ):
            # Integrate the symmetric and antisymmetric combinations of the
            # two final Bargmann copies. Their covariance blocks are (I−M)⁻¹
            # and −(I+M)⁻¹, respectively.
            cross_source = half[..., None] * final_cross
            left_slope = half[..., None] * final_slope
            right_slope = half[..., None] * final_slope.conj()
            rhs = np.concatenate((cross_source, right_slope), axis=-1)
            solved_minus = np.linalg.solve(minus, np.concatenate((rhs, source[..., None]), axis=-1))
            solved_plus = np.linalg.solve(plus, rhs)
            mean = solved_minus[..., -1]
            same = 0.5 * (solved_minus[..., :k] - solved_plus[..., :k])
            cross = 0.5 * (solved_minus[..., :-1] + solved_plus)
            same_q = initial_quadratic + np.einsum("bki,bkj->bij", cross_source, same)
            cross_q = np.einsum("bki,bkj->bij", cross_source, cross[..., :k])
            pair_q = np.concatenate((np.concatenate((same_q, cross_q), axis=-1),
                                     np.concatenate((cross_q, same_q), axis=-1)), axis=-2)
            single_l = linear[occupied] + np.einsum("bki,bk->bi", cross_source, mean)
            pair_l = np.concatenate((single_l, single_l), axis=-1)
            left = intercept + np.einsum("bks,bk->bs", left_slope, mean)
            right = intercept.conj() + np.einsum("bks,bk->bs", right_slope, mean)
            left_coeff = np.concatenate((initial_slope[occupied] + np.einsum("bks,bki->bis", left_slope, same),
                                         np.einsum("bks,bki->bis", left_slope, cross[..., :k])), axis=1)
            right_coeff = np.concatenate((np.einsum("bks,bki->bis", right_slope, cross[..., :k]),
                                          initial_slope[occupied].conj() + np.einsum("bks,bki->bis", right_slope, same)),
                                         axis=1)
            covariance = np.einsum("bks,bks->bs", left_slope, cross[..., k:])
            strength = projection.polynomial(pair_l, pair_q, constant, left, right, covariance, left_coeff, right_coeff)
            factor = weight * origin**2 * prefactor * np.exp(
                np.einsum("bk,bk->b", source, mean) + 1j * initial_energy * time[indices],
            )
            result[indices] += factor[:, None, None] * strength
    return result


def _harmonic_characteristic(channel, preparation, operator, time, max_projection_states):
    omega = channel.initial_frequencies_hartree
    final = channel.final_frequencies_hartree
    origin, linear, quadratic = _fc_parameters(omega, final, channel.rotation, channel.shift_au)
    polynomial = _operator_polynomial(linear, quadratic, omega, operator)
    if preparation.initial_quanta is not None:
        result = _projected_characteristic(
            time, channel, omega, linear, quadratic, origin, polynomial,
            preparation.initial_quanta, preparation.weights, max_projection_states,
        )
    else:
        constant, intercept, initial_slope, final_slope = polynomial
        modes = len(omega)
        thermal_energy = _KB_HARTREE_PER_K * preparation.temperature_kelvin
        energy = HARTREE_TO_WAVENUMBER * final
        log_weight = 2 * log(origin)
        log_activity = np.zeros(modes)
        if thermal_energy:
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                beta_omega = omega / thermal_energy
                log_weight += float(np.log(-np.expm1(-beta_omega)).sum())
            log_activity = np.concatenate((-beta_omega, log_activity))
            energy = np.concatenate((-HARTREE_TO_WAVENUMBER * omega, energy))
            slope = np.vstack((initial_slope, final_slope))
        else:
            linear = linear[modes:]
            quadratic = quadratic[modes:, modes:]
            slope = final_slope
        result = _thermal_characteristic(time, energy, log_activity, log_weight, linear, quadratic, constant, intercept, slope)
    if not np.all(np.isfinite(result)):
        raise ValueError("the harmonic characteristic exceeds the numerical range")
    return result
