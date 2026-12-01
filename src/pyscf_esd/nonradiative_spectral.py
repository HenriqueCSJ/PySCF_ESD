"""Positive small-space Golden Rule spectra for two prepared vibrational surfaces.

The tensor-product Ritz basis uses common rectilinear coordinates with a
constant diagonal inverse mass. Full quadratic mixing and local cubic/quartic
terms can act on every represented coordinate, including retained spectators.
The model uses hbar=1 in a consistent choice of units. Large harmonic problems
can continue to use the prepared IC and ISC correlation solvers.
"""

from dataclasses import dataclass, field
from math import ceil, erfc, pi, prod, sqrt, tau
from numbers import Integral
from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import eigsh

from ._harmonic_golden_rule import _RATE_FACTOR, _integer, _probabilities, _shape
from .anharmonic import HarmonicSpectators
from .harmonic import _KB_HARTREE_PER_K
from .spectral_properties import HARTREE_TO_WAVENUMBER
from .thermal_separable import _harmonic_characteristic


@dataclass(frozen=True)
class VibrationalSurface:
    """Potential 1/2 (q-center)' K (q-center) plus centered monomials.

    The residual maps tuples of coordinate exponents to coefficients. Supply a
    confining potential in the physical domain, then check basis convergence.
    The center has zero energy on its own surface.
    """

    center: ArrayLike
    curvature: ArrayLike
    residual: Mapping[tuple[int, ...], float] = field(default_factory=dict)


@dataclass(frozen=True)
class AffineVibronicOperator:
    """Complex amplitudes per mutually incoherent component.

    Arrays are constant[component], coordinate[component, j],
    momentum[component, k], and momentum_gradient[component, j, k]. The last
    multiplies (q_j p_k + p_k q_j)/2 with p=-i*d/dq. Coordinate origin is
    the common q=0. The variable offset keeps the operator decomposition
    when a coordinate expansion was fitted at a different point.
    """

    constant: ArrayLike
    coordinate: ArrayLike | None = None
    momentum: ArrayLike | None = None
    momentum_gradient: ArrayLike | None = None
    variable_offset: ArrayLike | None = None


@dataclass(frozen=True)
class VibrationalPreparation:
    """Levels are numbered from the ground state in the calculated spectrum.

    Supply k_B T in the model's energy unit and a level count for a normalized
    truncated Boltzmann distribution, or supply explicit level populations.
    """

    initial_levels: int = 1
    thermal_energy: float = 0.0
    level_weights: ArrayLike | None = None


@dataclass(frozen=True)
class PositiveTransitionSpectrum:
    """Positive line strengths and signed operator decomposition.

    Strength axes are (final level, initial level, component); initial weights
    are separate. Mismatch is final minus initial energy. The omitted final
    density estimate bounds level omission in the finite Ritz basis for a
    supplied Gaussian kernel, up to eigensolver and projection roundoff.
    Assess basis error and the initial thermal cutoff by refinement.
    """

    mismatch: np.ndarray
    populations: np.ndarray
    total_strength: np.ndarray
    constant_strength: np.ndarray
    variable_strength: np.ndarray
    interference_strength: np.ndarray
    initial_energies: np.ndarray
    final_energies: np.ndarray
    first_unretained_initial_energy: float | None
    first_unretained_final_energy: float | None
    first_unretained_final_mismatch: np.ndarray | None
    omitted_final_strength: np.ndarray
    basis_size: int

    def gaussian_density(self, sigma: float) -> np.ndarray:
        """Return densities per component for (constant, variable, cross, total)."""
        kernel = _gaussian(self.mismatch, sigma) * self.populations
        strengths = (self.constant_strength, self.variable_strength, self.interference_strength, self.total_strength)
        return np.stack([np.einsum("fi,fic->c", kernel, strength) for strength in strengths])

    def omitted_final_gaussian_bound(self, sigma: float) -> np.ndarray:
        """Bound level omission inside the finite basis, up to numerical precision."""
        if self.first_unretained_final_mismatch is None:
            return np.zeros(self.total_strength.shape[-1])
        lower_distance = np.maximum(self.first_unretained_final_mismatch, 0)
        return (_gaussian(lower_distance, sigma) * self.populations) @ self.omitted_final_strength


@dataclass(frozen=True)
class SeparableNonradiativeRate:
    """Rates by operator term and component, with error estimates for the retained model."""

    rate_s_inverse: np.ndarray
    quadrature_error_s_inverse: np.ndarray
    omitted_final_bound_s_inverse: np.ndarray
    time_points: int


def run_separable_nonradiative(
    active: PositiveTransitionSpectrum,
    *,
    spectators: HarmonicSpectators | None = None,
    gap_reference: Literal["surface_centers", "origin"],
    sigma_cm_inverse: float,
    spectator_temperature_kelvin: float = 0.0,
    max_time_points: int = 65_536,
) -> SeparableNonradiativeRate:
    """Evaluate a prepared Gaussian Golden Rule rate with a separable harmonic bath.

    Active coordinates carry the transition operator. The remaining coordinates
    have Duschinsky mixing and thermal harmonic populations within the bath.
    Use the same gap reference as for the active spectrum. Rates have rows
    for constant, variable, interference and total strengths, in that order.
    The error estimates cover integration and omitted final active levels
    within the supplied basis. Refine the active basis, populations and
    partition of coordinates to assess the quality of the physical model.
    """
    if not isinstance(active, PositiveTransitionSpectrum):
        raise TypeError("expected a prepared PositiveTransitionSpectrum")
    if gap_reference not in ("surface_centers", "origin"):
        raise ValueError("use surface_centers or origin for the gap reference")
    sigma = float(_shape(sigma_cm_inverse, (), "sigma_cm_inverse"))
    temperature = float(_shape(spectator_temperature_kelvin, (), "spectator_temperature_kelvin"))
    if sigma <= 0 or temperature < 0:
        raise ValueError("use a positive Gaussian width and nonnegative temperature")
    maximum = _integer(max_time_points, "max_time_points", 1)
    bath = _harmonic_characteristic(spectators, temperature * _KB_HARTREE_PER_K, 1)
    peak = _RATE_FACTOR / (sqrt(2 * pi) * sigma)
    omitted = peak * (active.populations @ active.omitted_final_strength)
    scale = HARTREE_TO_WAVENUMBER
    if not bath.energy.size:
        rates = (_RATE_FACTOR / scale) * active.gaussian_density(sigma / scale)
        return SeparableNonradiativeRate(rates, np.zeros_like(rates), omitted, 0)

    energies = active.mismatch.ravel() * scale
    origin_shift = bath.zero_point if gap_reference == "origin" else 0.0
    strengths = np.stack((
        active.constant_strength, active.variable_strength,
        active.interference_strength, active.total_strength,
    ), axis=-2)
    populated = strengths * active.populations[None, :, None, None]
    weights = populated.reshape(energies.size, 4, strengths.shape[-1])
    absolute = np.abs(weights)
    total_absolute = absolute.sum(axis=0)
    activity = absolute.sum(axis=(1, 2))
    keep = activity > 0
    if not keep.any():
        empty = np.zeros_like(total_absolute)
        return SeparableNonradiativeRate(empty, empty.copy(), omitted, 0)
    energies, weights, activity = energies[keep], weights[keep], activity[keep]
    log_activity = np.log(activity) - np.log(activity.sum())

    # Poisson summation gives copies of the broadened spectrum at each
    # sampling period. Bound their absolute contribution by exponential
    # moments of the combined active and harmonic strength distribution.
    alias_fraction = 1e-10
    trial_rates = np.geomspace(1e-6, 4.0, 28) / max(sigma, np.max(np.abs(bath.energy)))
    periods = []
    for sign in (-1, 1):
        candidates = []
        for rate in trial_rates:
            parameter = sign * rate
            moment = bath.log_moment(parameter) - origin_shift * parameter
            if not np.isfinite(moment):
                continue
            moment += np.logaddexp.reduce(log_activity + parameter * energies)
            gaussian_moment = moment + (rate * sigma)**2 / 2
            candidates.append(np.logaddexp(0.0, gaussian_moment - np.log(alias_fraction / 2)) / rate)
        if not candidates:
            raise ValueError("could not bound the harmonic bath at the supplied temperature")
        periods.append(min(candidates))
    step = tau / max(periods)
    time_window = 8.0 / sigma
    time_points = ceil(time_window / step) + 1
    if time_points > maximum:
        raise ValueError(f"separable rate requires {time_points} samples and exceeds max_time_points")

    flattened = weights.reshape(energies.size, -1)
    summation = flattened.sum(axis=0) / 2
    batch = max(1, 2**18 // energies.size)
    for start in range(1, time_points, batch):
        time = step * np.arange(start, min(start + batch, time_points))
        overlap = np.exp(-1j * time[:, None] * energies) @ flattened
        environment = bath.transform(time) * np.exp(1j * time * origin_shift - (sigma * time)**2 / 2)
        summation += np.real(environment[:, None] * overlap).sum(axis=0)
    rates = (_RATE_FACTOR * step / pi * summation).reshape(total_absolute.shape)
    time_fraction = erfc(sigma * step * (time_points - 1) / sqrt(2))
    error = peak * (activity.sum() * alias_fraction + total_absolute * time_fraction)
    positive_rows = np.array([0, 1, 3])
    if np.any(rates[positive_rows] < -error[positive_rows]):
        raise ValueError("the separable rate is negative beyond its integration error")
    rates[positive_rows] = np.maximum(0.0, rates[positive_rows])
    return SeparableNonradiativeRate(rates, error, omitted, time_points)


def _gaussian(mismatch, sigma):
    sigma = float(_shape(sigma, (), "sigma"))
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(-0.5 * (mismatch / sigma)**2) / (sqrt(tau) * sigma)


def _tensor(factors):
    matrix = factors[0]
    for factor in factors[1:]:
        matrix = kron(matrix, factor, format="csr")
    return matrix


def _local_operators(count, alpha, origin):
    # Project only after multiplication so boundary ladder excursions survive.
    padded = count + 4
    lowering = diags(np.sqrt(np.arange(1, padded)), 1, shape=(padded, padded), format="csr")
    displacement = (lowering + lowering.T) / sqrt(2 * alpha)
    derivative = sqrt(alpha / 2) * (lowering - lowering.T)
    coordinate = displacement + origin * eye(padded, format="csr")
    kinetic = -0.5 * (derivative @ derivative)
    weyl = (coordinate @ derivative + derivative @ coordinate) / 2
    return displacement, derivative[:count, :count], kinetic[:count, :count], weyl[:count, :count]


def _surface_matrix(surface, local, inverse_mass, origin, sizes):
    modes = len(sizes)
    center = _shape(surface.center, (modes,), "surface center")
    curvature = _shape(surface.curvature, (modes, modes), "surface curvature")
    if not np.allclose(curvature, curvature.T, rtol=1e-12, atol=0):
        raise ValueError("surface curvature must be symmetric")
    curvature = (curvature + curvature.T) / 2
    if np.linalg.eigvalsh(curvature)[0] <= 0:
        raise ValueError("the local quadratic curvature must be positive definite")

    powers = []
    for j, (displacement, _, _, _) in enumerate(local):
        unit = eye(displacement.shape[0], format="csr")
        centered = displacement + (origin[j] - center[j]) * unit
        padded_powers = [unit, centered, centered @ centered]
        padded_powers.extend([padded_powers[2] @ centered, padded_powers[2] @ padded_powers[2]])
        powers.append([matrix[:sizes[j], :sizes[j]] for matrix in padded_powers])

    polynomial = {}
    for exponents, coefficient in surface.residual.items():
        if len(exponents) != modes or any(not isinstance(k, Integral) or k < 0 for k in exponents):
            raise ValueError("residual exponents must be nonnegative integers for each coordinate")
        if not 3 <= sum(exponents) <= 4:
            raise ValueError("residual terms must be cubic or quartic")
        polynomial[exponents] = float(_shape(coefficient, (), "residual coefficient"))

    identity = [terms[0] for terms in powers]
    hamiltonian = csr_matrix((prod(sizes), prod(sizes)))
    for j in range(modes):
        factors = identity.copy()
        factors[j] = inverse_mass[j] * local[j][2] + 0.5 * curvature[j, j] * powers[j][2]
        hamiltonian += _tensor(factors)
        for k in range(j):
            if curvature[j, k]:
                factors = identity.copy()
                factors[j], factors[k] = powers[j][1], powers[k][1]
                hamiltonian += curvature[j, k] * _tensor(factors)
    for exponents, coefficient in polynomial.items():
        if coefficient:
            hamiltonian += coefficient * _tensor([power[n] for power, n in zip(powers, exponents, strict=True)])
    if not np.all(np.isfinite(hamiltonian.data)):
        raise ValueError("Hamiltonian coefficients exceed the numerical range")
    return (hamiltonian + hamiltonian.T) * 0.5


def _low_levels(matrix, selected):
    count = min(matrix.shape[0], selected + 1)
    if matrix.shape[0] <= 600:
        values, vectors = eigh(matrix.toarray(), subset_by_index=(0, count - 1))
    else:
        if count >= matrix.shape[0] - 1:
            raise ValueError("a large basis requires a truncated level count")
        start = np.random.default_rng(400).standard_normal(matrix.shape[0])
        values, vectors = eigsh(matrix, k=count, which="SA", v0=start, tol=1e-11)
    next_value = float(values[selected]) if count > selected else None
    return values[:selected], vectors[:, :selected], next_value


def _populations(preparation, energies, next_energy, degeneracy_atol):
    temperature = float(_shape(preparation.thermal_energy, (), "thermal_energy"))
    if temperature < 0 or (temperature and preparation.level_weights is not None):
        raise ValueError("choose nonnegative thermal_energy or explicit populations")
    if preparation.level_weights is not None:
        populations = _probabilities(preparation.level_weights, len(energies), "level_weights")
    elif temperature:
        populations = np.exp((energies[0] - energies) / temperature)
        populations /= populations.sum()
    else:
        populations = energies - energies[0] <= degeneracy_atol
        populations = populations / populations.sum()
    if next_energy is not None and next_energy - energies[-1] <= degeneracy_atol and populations[-1] > 0:
        raise ValueError("initial_levels cuts through a populated degenerate eigenspace")
    coincident = np.diff(energies) <= degeneracy_atol
    if np.any(coincident & ~np.isclose(populations[:-1], populations[1:], atol=1e-12, rtol=1e-9)):
        raise ValueError("populations in a degenerate eigenspace must be equal")
    return populations


def _operator_actions(operator, local, sizes, origin, vectors, constant):
    modes = len(sizes)
    components = len(constant)
    coordinate = np.zeros((components, modes), complex) if operator.coordinate is None else _shape(
        operator.coordinate, (components, modes), "coordinate", complex_allowed=True)
    momentum = np.zeros((components, modes), complex) if operator.momentum is None else _shape(
        operator.momentum, (components, modes), "momentum", complex_allowed=True)
    gradient = np.zeros((components, modes, modes), complex) if operator.momentum_gradient is None else _shape(
        operator.momentum_gradient, (components, modes, modes), "momentum_gradient", complex_allowed=True)
    identity = [eye(n, format="csr") for n in sizes]
    positions = [ops[0][:n, :n] + origin[j] * identity[j] for j, (ops, n) in enumerate(zip(local, sizes, strict=True))]
    actions = np.zeros((*vectors.shape, components), dtype=complex)
    if operator.variable_offset is not None:
        offset = _shape(operator.variable_offset, (components,), "variable_offset", complex_allowed=True)
        actions += vectors[:, :, None] * offset

    def accumulate(j, first, amplitudes, k=None, second=None):
        if np.any(amplitudes):
            factors = identity.copy()
            factors[j] = first
            if k is not None:
                factors[k] = second
            actions[:] += (_tensor(factors) @ vectors)[:, :, None] * amplitudes

    for j, (_, derivative, _, weyl) in enumerate(local):
        accumulate(j, positions[j], coordinate[:, j])
        accumulate(j, derivative, -1j * momentum[:, j])
        accumulate(j, weyl, -1j * gradient[:, j, j])
        for k, (_, other_derivative, _, _) in enumerate(local):
            if k != j:
                accumulate(j, positions[j], -1j * gradient[:, j, k], k, other_derivative)
    return actions


def common_harmonic_surfaces(channel) -> tuple[VibrationalSurface, VibrationalSurface, AffineVibronicOperator]:
    """Convert a prepared harmonic IC/ISC channel to the common initial frame.

    Use Hartree, unit inverse mass, and ``gap=channel.electronic_gap_hartree``
    with ``gap_reference='surface_centers'``. The initial frequencies are a
    possible ``basis_alpha``. ISC spin weights remain on the prepared channel
    and can be applied after evaluating the resolved component densities.
    """
    from .ic import ICChannel
    from .isc import ISCChannel

    if not isinstance(channel, (ICChannel, ISCChannel)):
        raise TypeError("expected a prepared ICChannel or ISCChannel")
    wi = channel.initial_frequencies_hartree
    wf = channel.final_frequencies_hartree
    rotation = channel.rotation
    initial = VibrationalSurface(np.zeros_like(wi), np.diag(wi**2))
    final = VibrationalSurface(-rotation.T @ channel.shift_au, rotation.T @ (wf[:, None]**2 * rotation))
    if isinstance(channel, ICChannel):
        # p=-i*grad, so the prepared first-order term -d.grad is -i*d.p.
        operator = AffineVibronicOperator([0.], momentum=-1j * channel.derivative_couplings_au[None, :])
    else:
        affine = channel._operator()
        slopes = (affine.ladder * np.sqrt(2 * wi[:, None])).T
        operator = AffineVibronicOperator(affine.constant, coordinate=slopes, variable_offset=affine.offset)
    return initial, final, operator


def positive_transition_spectrum(
    initial: VibrationalSurface,
    final: VibrationalSurface,
    operator: AffineVibronicOperator,
    *,
    inverse_mass: ArrayLike,
    basis_alpha: ArrayLike,
    basis_sizes: tuple[int, ...],
    final_levels: int,
    gap: float,
    gap_reference: Literal["surface_centers", "origin"],
    basis_origin: ArrayLike | None = None,
    preparation: VibrationalPreparation = VibrationalPreparation(),
    max_basis_size: int = 65_536,
    degeneracy_atol: float = 1e-10,
) -> PositiveTransitionSpectrum:
    """Build a spectrum in one to four explicitly retained coordinates.

    basis_alpha sets each Gaussian exponent (mass times angular frequency).
    Supply a signed gap (final minus initial) either between potential centers
    or between computed vibrational origins. Refine Ritz and level cutoffs
    for the target rate and report the supplied physical broadening separately.
    """
    modes = len(basis_sizes)
    if not 1 <= modes <= 4:
        raise ValueError("the pilot supports one to four retained coordinates")
    sizes = tuple(_integer(n, "basis size", 2) for n in basis_sizes)
    size = prod(sizes)
    if size > _integer(max_basis_size, "max_basis_size", 2):
        raise ValueError("basis exceeds max_basis_size")
    initial_levels = _integer(preparation.initial_levels, "initial_levels", 1)
    final_levels = _integer(final_levels, "final_levels", 1)
    if max(initial_levels, final_levels) > size:
        raise ValueError("level count exceeds the Ritz basis size")
    gap = float(_shape(gap, (), "gap"))
    degeneracy_atol = float(_shape(degeneracy_atol, (), "degeneracy_atol"))
    if gap_reference not in ("surface_centers", "origin") or degeneracy_atol < 0:
        raise ValueError("use surface_centers or origin and a nonnegative degeneracy tolerance")
    inverse_mass = _shape(inverse_mass, (modes,), "inverse_mass")
    alpha = _shape(basis_alpha, (modes,), "basis_alpha")
    if min(inverse_mass.min(), alpha.min()) <= 0:
        raise ValueError("inverse_mass and basis_alpha must be positive")
    origin = _shape(np.zeros(modes) if basis_origin is None else basis_origin, (modes,), "basis_origin")
    constant = np.asarray(operator.constant)
    if constant.ndim != 1 or constant.size == 0:
        raise ValueError("constant must contain one amplitude per component")
    constant = _shape(constant, constant.shape, "constant", complex_allowed=True)

    local = [_local_operators(*parameters) for parameters in zip(sizes, alpha, origin, strict=True)]
    initial_e, initial_v, next_initial = _low_levels(_surface_matrix(initial, local, inverse_mass, origin, sizes), initial_levels)
    final_e, final_v, next_final = _low_levels(_surface_matrix(final, local, inverse_mass, origin, sizes), final_levels)
    if next_final is not None and next_final - final_e[-1] <= degeneracy_atol:
        raise ValueError("final_levels cuts through a degenerate eigenspace")
    populations = _populations(preparation, initial_e, next_initial, degeneracy_atol)

    variable = _operator_actions(operator, local, sizes, origin, initial_v, constant)
    const_matrix = (final_v.T @ initial_v)[:, :, None] * constant
    var_matrix = np.einsum("nf,nic->fic", final_v, variable, optimize=True)
    amplitudes = const_matrix + var_matrix
    total_strength = np.abs(amplitudes)**2
    omitted = np.zeros((initial_levels, len(constant)))
    if next_final is not None:
        for component, condon in enumerate(constant):
            # Compute the projection residual directly. A difference of total
            # and retained norms can erase small complements near closure.
            residual = variable[:, :, component] + initial_v * condon - final_v @ amplitudes[:, :, component]
            omitted[:, component] = np.sum(np.abs(residual)**2, axis=0)
    energy_shift = gap if gap_reference == "surface_centers" else gap + initial_e[0] - final_e[0]
    mismatch = final_e[:, None] - initial_e + energy_shift
    next_mismatch = None if next_final is None else next_final - initial_e + energy_shift
    if not (np.all(np.isfinite(total_strength)) and np.all(np.isfinite(omitted)) and np.all(np.isfinite(mismatch))):
        raise ValueError("transition strengths or mismatch exceed the numerical range")
    return PositiveTransitionSpectrum(
        mismatch, populations, total_strength, np.abs(const_matrix)**2, np.abs(var_matrix)**2,
        2 * np.real(const_matrix.conj() * var_matrix), initial_e, final_e, next_initial, next_final,
        next_mismatch, omitted, size,
    )
