"""Select an active space and qualify prepared IC or ISC rates against the harmonic model."""

from dataclasses import dataclass, replace
from math import fsum, prod, sqrt
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Mapping

import numpy as np

from ._harmonic_golden_rule import _RATE_FACTOR, _comparison, _integer, _shape
from .anharmonic import HarmonicSpectators
from .harmonic import _KB_HARTREE_PER_K, _squared_magnitude
from .ic import ICBroadening, ICChannel, ICPreparation, ICResult, run_prepared_ic
from .isc import ISCBroadening, ISCChannel, ISCPreparation, ISCResult, run_prepared_isc
from .spectral_properties import HARTREE_TO_WAVENUMBER

if TYPE_CHECKING:
    from .nonradiative_spectral import SeparableNonradiativeRate


@dataclass(frozen=True)
class NonradiativeProtocolOptions:
    """Screening tolerances and numerical limits for a prepared hybrid calculation."""

    max_active_modes: int = 4
    anharmonic_tolerance: float = 0.01
    minimum_operator_coverage: float = 0.99
    max_cross_block: float = 0.05
    partition_rtol: float = 0.05
    numerical_rtol: float = 0.01
    rate_atol_s_inverse: float = 0.0
    basis_size_per_mode: int = 8
    basis_refinement: int = 2
    initial_levels: int = 12
    final_levels: int = 64
    max_basis_size: int = 16_384
    max_time_points: int = 100_001

    def __post_init__(self):
        for name, lower, upper in (
            ("anharmonic_tolerance", 0, 1),
            ("minimum_operator_coverage", 0, 1),
            ("max_cross_block", 0, 1),
            ("partition_rtol", 0, 1),
            ("numerical_rtol", 0, 1),
            ("rate_atol_s_inverse", 0, np.inf),
        ):
            value = float(_shape(getattr(self, name), (), name))
            if not lower <= value <= upper or (
                value == 0 and name in {"minimum_operator_coverage", "partition_rtol", "numerical_rtol"}
            ):
                raise ValueError(f"{name} is outside its permitted range")
            object.__setattr__(self, name, value)
        for name, minimum in (
            ("max_active_modes", 1),
            ("basis_size_per_mode", 2),
            ("basis_refinement", 1),
            ("initial_levels", 1),
            ("final_levels", 1),
            ("max_basis_size", 2),
            ("max_time_points", 5),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        if self.max_active_modes > 4:
            raise ValueError("max_active_modes cannot exceed four")


@dataclass(frozen=True)
class NonradiativeModeSelection:
    """Zero-based initial-frame mode indices and screening diagnostics."""

    active_modes: tuple[int, ...]
    spectator_modes: tuple[int, ...]
    eligible: bool
    reason: str | None
    diagnostics: dict


@dataclass(frozen=True)
class NonradiativeProtocolResult:
    """Full harmonic result and the qualified or provisional hybrid calculation."""

    baseline: ICResult | ISCResult
    selection: NonradiativeModeSelection
    hybrid: "SeparableNonradiativeRate | None"
    preferred_model: Literal["harmonic", "hybrid"]
    diagnostics: dict

    @property
    def hybrid_rate_s_inverse(self) -> float | None:
        if self.hybrid is None:
            return None
        resolved = self.hybrid.rate_s_inverse[-1]
        channel = self.baseline.channel
        weights = channel.spin_weights if isinstance(channel, ISCChannel) else None
        return float(resolved.sum() if weights is None else resolved @ weights)

    @property
    def rate_s_inverse(self) -> float:
        if self.preferred_model == "hybrid":
            return self.hybrid_rate_s_inverse
        if isinstance(self.baseline, ISCResult):
            return self.baseline.total_rate_s_inverse
        return self.baseline.rate_s_inverse


@dataclass(frozen=True)
class _ModeData:
    final_center: np.ndarray
    final_curvature: np.ndarray
    active_residuals: tuple[dict, dict]
    selection: NonradiativeModeSelection


def _prepared_inputs(channel, preparation, options):
    if not isinstance(options, NonradiativeProtocolOptions):
        raise TypeError("options must be NonradiativeProtocolOptions")
    if isinstance(channel, ICChannel):
        preparation_type, broadening_type, harmonic_solver = ICPreparation, ICBroadening, run_prepared_ic
    elif isinstance(channel, ISCChannel):
        preparation_type, broadening_type, harmonic_solver = ISCPreparation, ISCBroadening, run_prepared_isc
    else:
        raise TypeError("expected a prepared ICChannel or ISCChannel")
    if preparation is None:
        preparation = preparation_type()
    if not isinstance(preparation, preparation_type):
        raise TypeError(f"preparation must be {preparation_type.__name__}")
    return preparation, broadening_type, harmonic_solver


def _scored_residual(residual, amplitudes, frequency):
    if residual is None:
        return {}
    if not isinstance(residual, Mapping):
        raise TypeError("a residual must map cubic or quartic exponent tuples to coefficients")
    terms = {}
    log_frequency = np.log(frequency)
    for powers, value in residual.items():
        if (not isinstance(powers, tuple) or len(powers) != len(frequency)
                or any(isinstance(power, bool) or not isinstance(power, Integral) or power < 0
                       for power in powers)
                or sum(powers) not in (3, 4)):
            raise ValueError("residual exponents must be cubic or quartic in the full initial frame")
        coefficient = float(_shape(value, (), "residual coefficient"))
        if coefficient:
            support = tuple(index for index, power in enumerate(powers) if power)
            # Compare the term at oscillator RMS amplitudes to one local quantum.
            quantum = np.exp(np.dot(powers, log_frequency) / sum(powers))
            with np.errstate(over="ignore", invalid="ignore"):
                strength = abs(coefficient) * np.prod(amplitudes**np.asarray(powers)) / quantum
            if not np.isfinite(strength):
                raise ValueError("anharmonic screening score exceeds the numerical range")
            terms[powers] = (float(strength), support, coefficient)
    return terms


def _sum_unretained(terms, active):
    return fsum(score for score, support, _ in terms.values() if not active.issuperset(support))


def _mode_data(channel, preparation, initial_residual, final_residual, options):
    initial_omega, final_omega = channel.initial_frequencies_hartree, channel.final_frequencies_hartree
    rotation = channel.rotation
    center = -rotation.T @ channel.shift_au
    curvature = rotation.T @ (final_omega[:, None]**2 * rotation)
    curvature = (curvature + curvature.T) / 2
    occupations = preparation._mean_occupation(initial_omega)
    components = channel._operator().ladder
    strengths = (2 * occupations[:, None] + 1) * _squared_magnitude(components)
    total_strength = strengths.sum(axis=0)
    if not np.all(np.isfinite(total_strength)):
        raise ValueError("mode-integrated operator strength exceeds the numerical range")
    component_fractions = np.divide(
        strengths, total_strength, out=np.zeros_like(strengths), where=total_strength > 0,
    )
    thermal_energy = preparation.temperature_kelvin * _KB_HARTREE_PER_K
    if thermal_energy:
        with np.errstate(over="ignore", under="ignore"):
            final_variance = 0.5 / final_omega / np.tanh(final_omega / (2 * thermal_energy))
    else:
        final_variance = 0.5 / final_omega
    terms = (
        _scored_residual(initial_residual, np.sqrt((2 * occupations + 1) / (2 * initial_omega)), initial_omega),
        _scored_residual(final_residual, np.sqrt(rotation.T**2 @ final_variance), np.sqrt(curvature.diagonal())),
    )
    ordered = sorted(item for surface in terms for item in surface.values())
    active: set[int] = set()
    remaining = fsum(_sum_unretained(surface, active) for surface in terms)
    for _, support, _ in reversed(ordered):
        if remaining <= options.anharmonic_tolerance:
            break
        if not active.issuperset(support):
            active.update(support)
            remaining = fsum(_sum_unretained(surface, active) for surface in terms)
    anharmonic_modes = tuple(sorted(active))
    if active:
        # A spin-specific promoting mode can be important even when its spin
        # component has a small rate or a small population.
        while True:
            coverage = component_fractions[sorted(active), :].sum(axis=0)
            unmet = (total_strength > 0) & (coverage + 1e-14 < options.minimum_operator_coverage)
            if not np.any(unmet):
                break
            importance = component_fractions[:, unmet].max(axis=1)
            importance[sorted(active)] = -1
            active.add(int(importance.argmax()))
    selected = tuple(sorted(active))
    spectators = tuple(index for index in range(len(initial_omega)) if index not in active)
    active_strength = strengths[list(selected)].sum(axis=0)
    coverage = np.ones_like(total_strength)
    np.divide(active_strength, total_strength, out=coverage, where=total_strength > 0)
    spin_weights = channel.spin_weights if isinstance(channel, ISCChannel) else None
    weights = np.ones_like(total_strength) if spin_weights is None else spin_weights
    weighted_total = float(total_strength @ weights)
    weighted_coverage = float(active_strength @ weights / weighted_total) if weighted_total else 1.0
    leakage = 0.0
    if selected and spectators:
        diagonal = np.sqrt(curvature.diagonal())
        block = curvature[np.ix_(selected, spectators)]
        leakage = float(np.linalg.norm(block / np.outer(diagonal[list(selected)], diagonal[list(spectators)]), 2))

    reason = None
    if initial_residual is None and final_residual is None:
        reason = "anharmonicity_unassessed"
    elif not anharmonic_modes:
        reason = "anharmonic_score_below_threshold"
    elif len(selected) > options.max_active_modes:
        reason = "active_mode_limit_exceeded"
    elif leakage > options.max_cross_block:
        reason = "active_spectator_curvature_exceeds_tolerance"
    active_residuals = tuple(
        {tuple(powers[index] for index in selected): coefficient
         for powers, (_, support, coefficient) in surface.items() if active.issuperset(support)}
        for surface in terms
    )
    selection = NonradiativeModeSelection(selected, spectators, reason is None, reason, {
        "active_mode_labels": [channel.initial_mode_labels[index] for index in selected],
        "spectator_mode_labels": [channel.initial_mode_labels[index] for index in spectators],
        "anharmonic_seed_modes": list(anharmonic_modes),
        "promoting_modes_added": sorted(active.difference(anharmonic_modes)),
        "residual_supplied_by_surface": [initial_residual is not None, final_residual is not None],
        "residual_scores_by_surface": [
            [{"exponents": list(powers), "score": score, "retained": active.issuperset(support)}
             for powers, (score, support, _) in surface.items()]
            for surface in terms
        ],
        "omitted_anharmonic_score_by_surface": [_sum_unretained(surface, active) for surface in terms],
        "anharmonic_tolerance": options.anharmonic_tolerance,
        "operator_strength_hartree2_by_mode_and_component": strengths.tolist(),
        "operator_coverage_by_component": coverage.tolist(),
        "weighted_operator_coverage": weighted_coverage,
        "minimum_operator_coverage": options.minimum_operator_coverage,
        "normalised_active_spectator_curvature": leakage,
        "max_cross_block": options.max_cross_block,
        "max_active_modes": options.max_active_modes,
    })
    return _ModeData(center, curvature, active_residuals, selection)


def select_nonradiative_modes(
    channel: ICChannel | ISCChannel,
    *,
    preparation: ICPreparation | ISCPreparation | None = None,
    initial_residual: Mapping[tuple[int, ...], float] | None = None,
    final_residual: Mapping[tuple[int, ...], float] | None = None,
    options: NonradiativeProtocolOptions = NonradiativeProtocolOptions(),
) -> NonradiativeModeSelection:
    """Screen supplied local cubic and quartic terms without evaluating a rate.

    Exponents use the full signed initial normal-mode frame. The polynomial on
    each surface is evaluated relative to its own center. Coefficients use Hartree
    and the channel's mass-weighted coordinate units. Omitting both maps leaves
    anharmonicity unassessed. Omitted scores and operator coverage describe
    integrated activity, with no bound on the resonance rate.
    """
    preparation, _, _ = _prepared_inputs(channel, preparation, options)
    return _mode_data(channel, preparation, initial_residual, final_residual, options).selection


def _block_parameters(data, modes):
    curvature = data.final_curvature[np.ix_(modes, modes)]
    eigenvalues, vectors = np.linalg.eigh(curvature)
    rotation = vectors.T
    return np.sqrt(eigenvalues), rotation, -rotation @ data.final_center[list(modes)]


def _harmonic_surrogate(channel, data):
    # Retain both principal blocks in their own final normal coordinates.
    # Keep the initial frame, the final center, and the electronic-minima gap.
    active, spectators = data.selection.active_modes, data.selection.spectator_modes
    size = len(channel.initial_frequencies_hartree)
    frequencies = np.empty(size)
    rotation = np.zeros((size, size))
    shift = np.empty(size)
    for modes in (active, spectators):
        block_frequencies, block_rotation, block_shift = _block_parameters(data, modes)
        frequencies[list(modes)] = block_frequencies
        rotation[np.ix_(modes, modes)] = block_rotation
        shift[list(modes)] = block_shift
    surfaces = {
        "final_frequencies_hartree": frequencies, "rotation": rotation, "shift_au": shift,
        "final_mode_labels": None,
    }
    if isinstance(channel, ICChannel):
        coupling = channel.derivative_couplings_au.copy()
        coupling[list(spectators)] = 0
        return replace(channel, derivative_couplings_au=coupling, **surfaces)
    affine = channel._operator()
    slopes = affine.ladder * np.sqrt(2 * channel.initial_frequencies_hartree[:, None])
    slopes[list(spectators)] = 0
    # This guard compares total amplitudes. Combine the offset with the
    # constant when creating the initial-origin surrogate ISCChannel.
    return replace(channel, soc_hartree=affine.constant + affine.offset, soc_derivatives=slopes,
                   expansion_origin="initial", **surfaces)


def _resolved_total(result):
    error = np.asarray(result.diagnostics["convergence_error_s_inverse"])
    if isinstance(result, ICResult):
        return np.array([result.rate_s_inverse]), error.reshape(1)
    return result.rate_s_inverse, error[-1]


def _confining_residual(residual, alpha):
    if not residual:
        return True
    # A sufficient confinement test using weighted AM–GM on sign-changing
    # quartics. Harmonic curvature controls axes without cubic activity.
    quartic_margin = np.zeros(len(alpha))
    cubic_axes = np.zeros(len(alpha), dtype=bool)
    for powers, coefficient in residual.items():
        degrees = np.asarray(powers)
        if sum(powers) == 3:
            cubic_axes |= degrees > 0
            continue
        scaled = coefficient * np.prod((1 / np.sqrt(alpha))**degrees)
        if np.any(degrees == 4):
            quartic_margin[degrees == 4] += scaled
        elif scaled < 0 or np.any(degrees % 2):
            quartic_margin -= abs(scaled) * degrees / 4
    return bool(np.all(quartic_margin >= 0) and np.all(quartic_margin[cubic_axes] > 0))


def _initial_omission(active, thermal_energy, operator, alpha, size, sigma):
    retained = len(active.initial_energies)
    if not thermal_energy or active.first_unretained_initial_energy is None:
        return 0.0, np.zeros_like(operator.constant, dtype=float)
    ground = active.initial_energies[0]
    kept_partition = np.exp((ground - active.initial_energies) / thermal_energy).sum()
    partition_upper = (active.basis_size - retained) * np.exp(
        (ground - active.first_unretained_initial_energy) / thermal_energy,
    )
    missing_population = float(partition_upper / (kept_partition + partition_upper))
    # Bound the truncated coordinate/momentum matrix norms using the
    # oscillator lowering norm sqrt(size - 1).
    amplitude_bound = abs(operator.constant + operator.variable_offset)
    if operator.coordinate is not None:
        amplitude_bound += abs(operator.coordinate) @ np.sqrt(2 * (size - 1) / alpha)
    if operator.momentum is not None:
        amplitude_bound += abs(operator.momentum) @ np.sqrt(2 * (size - 1) * alpha)
    kernel_peak = _RATE_FACTOR / (sqrt(2 * np.pi) * sigma)
    return missing_population, missing_population * kernel_peak * amplitude_bound**2


def _hybrid_at_basis(model, *, size, broadening, temperature, options):
    from .nonradiative_spectral import (
        VibrationalPreparation, positive_transition_spectrum, run_separable_nonradiative,
    )

    initial, final, operator, alpha, spectators, gap = model
    basis_sizes = (size,) * len(alpha)
    dimension = prod(basis_sizes)
    thermal_energy = temperature * _KB_HARTREE_PER_K
    active = positive_transition_spectrum(
        initial, final, operator, inverse_mass=np.ones_like(alpha), basis_alpha=alpha,
        basis_sizes=basis_sizes, final_levels=min(options.final_levels, dimension),
        gap=gap, gap_reference="surface_centers",
        preparation=VibrationalPreparation(min(options.initial_levels, dimension) if thermal_energy else 1,
                                           thermal_energy),
        max_basis_size=options.max_basis_size,
    )
    sigma = broadening.width_cm_inverse
    result = run_separable_nonradiative(
        active, spectators=spectators, gap_reference="surface_centers", sigma_cm_inverse=sigma,
        spectator_temperature_kelvin=temperature, max_time_points=options.max_time_points,
    )
    omitted_final = result.omitted_final_bound_s_inverse
    if spectators is None:
        omitted_final = (_RATE_FACTOR / HARTREE_TO_WAVENUMBER
                         * active.omitted_final_gaussian_bound(sigma / HARTREE_TO_WAVENUMBER))
        result = replace(result, omitted_final_bound_s_inverse=omitted_final)
    missing_population, omitted_initial = _initial_omission(active, thermal_energy, operator, alpha, size, sigma)
    report = {
        "basis_sizes": list(basis_sizes),
        "basis_dimension": active.basis_size,
        "retained_initial_levels": len(active.initial_energies),
        "retained_final_levels": len(active.final_energies),
        "initial_omitted_population_bound_in_basis": missing_population,
        "initial_omitted_rate_bound_s_inverse": omitted_initial.tolist(),
        "final_omitted_rate_bound_s_inverse": omitted_final.tolist(),
        "quadrature_error_s_inverse": result.quadrature_error_s_inverse.tolist(),
        "time_points": result.time_points,
    }
    error = result.quadrature_error_s_inverse[-1] + omitted_final + omitted_initial
    return result, error, report


def run_nonradiative(
    channel: ICChannel | ISCChannel,
    *,
    broadening: ICBroadening | ISCBroadening,
    preparation: ICPreparation | ISCPreparation | None = None,
    initial_residual: Mapping[tuple[int, ...], float] | None = None,
    final_residual: Mapping[tuple[int, ...], float] | None = None,
    options: NonradiativeProtocolOptions = NonradiativeProtocolOptions(),
) -> NonradiativeProtocolResult:
    """Evaluate a full harmonic baseline and qualify a separable hybrid when supported.

    Hybrid calculations use Gaussian broadening, Boltzmann preparation, and
    residuals centered on each surface in the full signed initial mode frame.
    The transition operator acts on active modes. The harmonic bath retains
    mixing within its block. The harmonic comparison screens the partition
    at the requested gap and width. Basis refinement and level bounds address
    numerical errors in the supplied model.
    """
    preparation, broadening_type, harmonic_solver = _prepared_inputs(channel, preparation, options)
    if not isinstance(broadening, broadening_type):
        raise TypeError(f"broadening must be {broadening_type.__name__}")
    data = _mode_data(channel, preparation, initial_residual, final_residual, options)
    selection = data.selection
    active, spectators = selection.active_modes, selection.spectator_modes
    controls = {
        "max_time_points": options.max_time_points,
        "convergence_atol_s_inverse": options.rate_atol_s_inverse,
    }
    baseline = harmonic_solver(channel, preparation=preparation, broadening=broadening, **controls)
    spin_weights = channel.spin_weights if isinstance(channel, ISCChannel) else None
    diagnostics = {
        "baseline_converged": baseline.converged,
        "assumptions": (
            "Each supplied residual describes its surface over the coordinates sampled by the Ritz basis.",
            "A surface without supplied residual coefficients retains its harmonic potential.",
            "The active and spectator surface blocks are separable; omitted operator slopes are set to zero.",
            "Harmonic partition agreement is assessed at the supplied gap, preparation and physical width.",
            "Level bounds apply within the Ritz basis; basis changes are estimates of sensitivity.",
        ),
    }

    def fallback(reason, hybrid=None):
        diagnostics["reason"] = reason
        return NonradiativeProtocolResult(baseline, selection, hybrid, "harmonic", diagnostics)

    if not selection.eligible:
        return fallback(selection.reason)
    if broadening.kind != "gaussian":
        return fallback("hybrid_requires_gaussian_broadening")
    if preparation.initial_quanta is not None:
        return fallback("hybrid_requires_boltzmann_preparation")
    if not baseline.converged:
        return fallback("full_harmonic_reference_unconverged")
    alpha = channel.initial_frequencies_hartree[list(active)]
    if not all(_confining_residual(residual, alpha) for residual in data.active_residuals):
        return fallback("active_residual_confinement_unqualified")
    if (options.basis_size_per_mode + options.basis_refinement)**len(active) > options.max_basis_size:
        return fallback("refined_active_basis_exceeds_limit")
    try:
        from scipy.sparse.linalg import ArpackError

        from .nonradiative_spectral import VibrationalSurface, common_harmonic_surfaces
    except ImportError as exc:
        diagnostics["detail"] = str(exc)
        return fallback("hybrid_dependencies_unavailable")

    reference, reference_error = _resolved_total(baseline)
    surrogate, partition_error = reference, np.zeros_like(reference)
    spectator_model = None
    if spectators:
        try:
            surrogate_channel = _harmonic_surrogate(channel, data)
            surrogate_result = harmonic_solver(
                surrogate_channel, preparation=preparation, broadening=broadening, **controls,
            )
            surrogate, surrogate_error = _resolved_total(surrogate_result)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            diagnostics["detail"] = str(exc)
            return fallback("partitioned_harmonic_reference_unavailable")
        partition_error = abs(surrogate - reference) + reference_error + surrogate_error
        spectator_model = HarmonicSpectators(
            channel.initial_frequencies_hartree[list(spectators)],
            surrogate_channel.final_frequencies_hartree[list(spectators)], 0, 0,
            surrogate_channel.rotation[np.ix_(spectators, spectators)], surrogate_channel.shift_au[list(spectators)],
        )
    partition_ok = (not spectators or surrogate_result.converged) and _comparison(
        partition_error, reference, options.partition_rtol, options.rate_atol_s_inverse, spin_weights,
    )
    diagnostics["harmonic_partition"] = {
        "full_rate_s_inverse_by_component": reference.tolist(),
        "partitioned_rate_s_inverse_by_component": surrogate.tolist(),
        "absolute_change_s_inverse_by_component": abs(surrogate - reference).tolist(),
        "change_plus_harmonic_numerical_errors_s_inverse": partition_error.tolist(),
        "relative_tolerance": options.partition_rtol,
        "passed": partition_ok,
    }
    if not partition_ok:
        return fallback("harmonic_partition_rate_mismatch")

    _, _, full_operator = common_harmonic_surfaces(channel)
    operator = replace(
        full_operator,
        coordinate=None if full_operator.coordinate is None else full_operator.coordinate[:, list(active)],
        momentum=None if full_operator.momentum is None else full_operator.momentum[:, list(active)],
        variable_offset=(np.zeros_like(full_operator.constant) if full_operator.variable_offset is None
                         else full_operator.variable_offset),
    )
    initial_surface = VibrationalSurface(np.zeros(len(active)), np.diag(alpha**2), data.active_residuals[0])
    final_surface = VibrationalSurface(
        data.final_center[list(active)], data.final_curvature[np.ix_(active, active)], data.active_residuals[1],
    )
    model = (initial_surface, final_surface, operator, alpha, spectator_model, channel.electronic_gap_hartree)
    diagnostics["hybrid_numerics"] = {}
    monitor = diagnostics["hybrid_numerics"]
    try:
        first, first_error, monitor["coarse"] = _hybrid_at_basis(
            model, size=options.basis_size_per_mode, broadening=broadening,
            temperature=preparation.temperature_kelvin, options=options,
        )
        hybrid, refined_error, monitor["refined"] = _hybrid_at_basis(
            model, size=options.basis_size_per_mode + options.basis_refinement, broadening=broadening,
            temperature=preparation.temperature_kelvin, options=options,
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, ArpackError) as exc:
        diagnostics["detail"] = str(exc)
        return fallback("hybrid_numerics_unavailable")
    resolved = hybrid.rate_s_inverse[-1]
    change = abs(resolved - first.rate_s_inverse[-1])
    error_budget = change + refined_error + first_error
    accepted = np.all(np.isfinite(error_budget)) and _comparison(
        error_budget, resolved, options.numerical_rtol, options.rate_atol_s_inverse, spin_weights,
    )
    monitor.update({
        "basis_refinement_change_s_inverse_by_component": change.tolist(),
        "change_plus_finite_basis_errors_s_inverse": error_budget.tolist(),
        "relative_tolerance": options.numerical_rtol,
        "absolute_tolerance_s_inverse": options.rate_atol_s_inverse,
        "passed": bool(accepted),
    })
    if not accepted:
        return fallback("hybrid_numerical_coverage_insufficient", hybrid)
    diagnostics["reason"] = None
    return NonradiativeProtocolResult(baseline, selection, hybrid, "hybrid", diagnostics)
