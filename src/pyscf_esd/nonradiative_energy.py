"""Zero-temperature IC and ISC with local corrections to vibrational energies."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import ceil, erfc, exp, fsum, isfinite, log, pi, sqrt, tau
from sys import float_info

import numpy as np

from ._harmonic_golden_rule import _RATE_FACTOR, _integer, _shape
from .anharmonic import HarmonicSpectators
from .anharmonic_energy import EnergyModeAssessment
from .ic import ICBroadening, ICChannel
from .isc import ISCBroadening, ISCChannel
from .spectral_properties import HARTREE_TO_WAVENUMBER
from .thermal_separable import _harmonic_characteristic


_FREQUENCY_ATOL_HARTREE = 1e-12
_ALIAS_FRACTION = 1e-12
_QUADRATIC_MARGIN = 1e-6


@dataclass(frozen=True)
class EnergyCorrectedNonradiativeResult:
    """Two rates and their numerical errors for the supplied harmonic amplitudes."""

    harmonic_rate_s_inverse: float
    corrected_rate_s_inverse: float
    harmonic_error_s_inverse: float
    corrected_error_s_inverse: float
    converged: bool
    diagnostics: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _mode_corrections(assessments, frequencies, labels):
    spacings = frequencies.copy()
    shifts = []
    modes = {}
    for assessment in assessments:
        if not isinstance(assessment, EnergyModeAssessment):
            raise TypeError("corrections must be EnergyModeAssessment instances")
        index = _integer(assessment.mode, "mode")
        if index >= len(frequencies) or index in modes:
            raise ValueError("correction modes must be unique valid indices on their own surface")
        frequency = float(_shape(assessment.harmonic_frequency_hartree, (), "harmonic mode frequency"))
        if abs(frequency - frequencies[index]) > _FREQUENCY_ATOL_HARTREE:
            raise ValueError(f"correction frequency does not match channel mode {labels[index]}")
        row = {"mode": index, "label": labels[index], "status": assessment.status,
               "applied": assessment.status == "qualified"}
        if row["applied"]:
            spacing = float(_shape(assessment.effective_spacing_hartree, (), "effective spacing"))
            if spacing <= 0:
                raise ValueError("the accepting phase ladder requires positive effective spacings")
            shifts.append(float(_shape(assessment.ground_shift_hartree, (), "ground energy shift")))
            spacings[index] = spacing
            row.update(ground_shift_hartree=shifts[-1], effective_spacing_hartree=spacing)
        modes[index] = row
    return spacings, fsum(shifts), [modes[index] for index in sorted(modes)]


def _fixed_strength(channel):
    """Build the full ground-state strength trace in the original oscillator basis."""
    initial, final = channel.initial_frequencies_hartree, channel.final_frequencies_hartree
    operator = channel._operator()
    constant = operator.constant + operator.offset
    # On the initial vacuum both signed ladder operators have the same action.
    ladder = operator.ladder
    if isinstance(channel, ISCChannel) and channel.spin_weights is not None:
        weights = np.sqrt(channel.spin_weights)
        constant = constant * weights
        ladder = ladder * weights
    if not np.any(constant) and not np.any(ladder):
        return None, np.zeros(initial.size + 1)
    if not np.any(channel.shift_au) and np.array_equal(
        final[:, None] * channel.rotation, channel.rotation * initial,
    ):
        # Exactly matched oscillator bases have only an origin and single
        # final quanta. Rotate these amplitudes before taking their strengths.
        strength = np.r_[np.sum(abs(constant)**2), np.sum(abs(channel.rotation @ ladder)**2, axis=1)]
        return None, strength
    derivatives = ladder * np.sqrt(2 * initial[:, None])
    # The oscillator overlaps are real. The real and imaginary operator lanes
    # add incoherently, while each lane retains its mode interference.
    dipole = np.r_[constant.real, constant.imag]
    derivatives = np.column_stack((derivatives.real, derivatives.imag))
    bath = HarmonicSpectators(initial, final, 0, 0, channel.rotation, channel.shift_au)
    model = _harmonic_characteristic(bath, 0., 1, dipole=dipole, derivatives=derivatives)
    closure = float(dipole @ dipole) if model.dipole is None else model.dipole.strength
    return model, closure


def _tilted_grid(log_moment, sigma, scale, max_time_points):
    """Bound Gaussian replicas with two-sided exponential moment estimates."""
    slopes = np.geomspace(1e-6, 4., 28) / scale
    tilts = np.r_[0., slopes, -slopes]
    for level, tilt in sorted((log_moment(float(value)), float(value)) for value in tilts):
        if not isfinite(level):
            continue
        periods = []
        for sign in (-1, 1):
            candidates = ((log_moment(tilt + sign * slope), slope) for slope in slopes)
            periods.append(min(
                (np.logaddexp(0., moment - level - log(_ALIAS_FRACTION / 2)) / slope
                 for moment, slope in candidates if isfinite(moment)),
                default=np.inf,
            ))
        period = max(periods)
        if not isfinite(period) or period <= 0:
            continue
        step = tau / float(period)
        required = 8. / (sigma * step)
        if isfinite(required) and required <= max_time_points - 1:
            return tilt, step, max(5, ceil(required) + 1), level
    raise ValueError("the energy-corrected trace requires a larger reliable time grid")


def _roundoff_fraction(model, tilt):
    activities = np.exp(0.5 * (model.log_activity + tilt * model.energy))
    matrix = activities[:, None] * model.quadratic * activities[None, :]
    inverse_bound = 1 / (1 - np.max(abs(np.linalg.eigvalsh(matrix))))
    source_norm = np.linalg.norm(activities * model.linear)
    condition = 1.0
    if model.dipole is not None:
        slope_norm = np.linalg.norm(activities[:, None] * model.dipole.slope)
        mean_bound = np.linalg.norm(model.dipole.constant) + slope_norm * source_norm * inverse_bound
        polynomial_bound = mean_bound**2 + slope_norm**2 * inverse_bound
        _, normalized_polynomial = model._gaussian_moments(matrix, activities)
        condition = max(1., polynomial_bound / (model.dipole.strength * normalized_polynomial))
    work = (len(model.energy) + 1) * inverse_bound**2 * (1 + inverse_bound * source_norm**2)
    return float(64 * np.finfo(float).eps * work * condition)


def _estimate(model, strength, spacings, gap, broadening, max_time_points, exclude_uphill):
    if exclude_uphill and gap > 0:
        return 0., 0., {"status": "closed_0_0", "time_points": 0}
    if not np.any(strength):
        return 0., 0., {"status": "zero_operator", "time_points": 0}
    energy = spacings * HARTREE_TO_WAVENUMBER
    origin = gap * HARTREE_TO_WAVENUMBER
    if not np.all(np.isfinite(energy)) or not isfinite(origin):
        raise ValueError("the corrected vibrational energies exceed the numerical range")
    sigma = broadening.width_cm_inverse
    log_peak = log(_RATE_FACTOR / sqrt(2 * pi)) - log(sigma)
    if model is None:
        occupied = strength > 0
        with np.errstate(over="ignore"):
            scaled = (origin + np.r_[0., energy][occupied]) / sigma
            line_logs = np.log(strength[occupied]) - 0.5 * scaled**2
        log_rate = log_peak + float(np.logaddexp.reduce(line_logs))
        if log_rate < log(float_info.min):
            return 0., float_info.min, {"status": "numerical_underflow_bound", "time_points": 0}
        if not isfinite(log_rate) or log_rate >= log(float_info.max):
            raise ValueError("the exact sideband rate exceeds the numerical range")
        return exp(log_rate), 0., {"status": "exact_origin_and_sidebands", "time_points": 0}
    if not isfinite(strength):
        raise ValueError("the harmonic coupling strength exceeds the numerical range")
    model = replace(model, energy=energy, zero_point=0., constant_quadratic=None, sidebands=None)
    log_strength = log(strength)

    @lru_cache(maxsize=None)
    def log_moment(eta):
        return (log_strength + model.log_moment(eta, quadratic_margin=_QUADRATIC_MARGIN)
                + eta * origin + 0.5 * (eta * sigma)**2)

    tilt, step, count, bound = _tilted_grid(log_moment, sigma, max(sigma, float(energy.max())), max_time_points)
    log_scale = log_peak + bound
    if log_scale < log(float_info.min):
        return 0., float_info.min, {"status": "numerical_underflow_bound", "time_points": 0}
    if log_scale >= log(float_info.max):
        raise ValueError("the tilted rate bound exceeds the numerical range")
    scale = exp(log_scale)
    moment = model.log_moment(tilt, quadratic_margin=_QUADRATIC_MARGIN)
    normalized = replace(model, log_prefactor=model.log_prefactor - moment)
    phase = origin + sigma * (sigma * tilt)
    blocks = []
    for begin in range(0, count, 4096):
        time = step * np.arange(begin, min(begin + 4096, count))
        values = normalized.transform(time + 1j * tilt) * np.exp(-0.5 * (sigma * time)**2 - 1j * phase * time)
        if begin == 0:
            values[0] *= .5
        blocks.append(float(values.real.sum()))
    rate = scale * (sigma * step * sqrt(2 / pi) * fsum(blocks))
    tail = scale * erfc(sigma * step * (count - 1) / sqrt(2))
    alias = scale * _ALIAS_FRACTION
    roundoff = scale * _roundoff_fraction(model, tilt)
    error = tail + alias + roundoff
    if not isfinite(rate) or not isfinite(error) or rate < -error:
        raise ValueError("the energy-corrected rate exceeds its numerical bounds")
    return max(0., rate), error, {
        "status": "tilted_gaussian_trace", "time_points": count,
        "tilt_inverse_cm": tilt, "time_step_inverse_cm": step,
        "tail_bound_s_inverse": tail, "alias_bound_s_inverse": alias,
        "arithmetic_scale_estimate_s_inverse": roundoff,
    }


def run_energy_corrected_nonradiative(
    channel: ICChannel | ISCChannel,
    broadening: ICBroadening | ISCBroadening,
    *,
    initial_corrections: tuple[EnergyModeAssessment, ...] = (),
    final_corrections: tuple[EnergyModeAssessment, ...] = (),
    exclude_uphill: bool = False,
    max_time_points: int = 100_001,
    convergence_rtol: float = 0.005,
    convergence_atol_s_inverse: float = 0.0,
) -> EnergyCorrectedNonradiativeResult:
    """Compare harmonic and energy-only rates from a harmonic vibrational vacuum.

    Qualified one-dimensional corrections shift endpoint zero-point energies
    and replace selected final progression spacings by effective fundamentals.
    All overlap amplitudes, operator matrix elements, Duschinsky mixing and
    electronic-minimum energies come from the original prepared channel.
    This API uses a Gaussian in wavenumbers. Set ``exclude_uphill=True`` to
    exclude positive signed 0–0 gaps before broadening. The numerical errors
    do not measure model accuracy.
    """
    if not (isinstance(channel, ICChannel) and isinstance(broadening, ICBroadening)
            or isinstance(channel, ISCChannel) and isinstance(broadening, ISCBroadening)):
        raise TypeError("expected a prepared IC or ISC channel and its matching broadening")
    if broadening.kind != "gaussian":
        raise ValueError("energy-only corrections require Gaussian broadening")
    if not isinstance(exclude_uphill, (bool, np.bool_)):
        raise TypeError("exclude_uphill must be a boolean")
    maximum = _integer(max_time_points, "max_time_points", 5)
    rtol = float(_shape(convergence_rtol, (), "convergence_rtol"))
    atol = float(_shape(convergence_atol_s_inverse, (), "convergence_atol_s_inverse"))
    if rtol <= 0 or atol < 0:
        raise ValueError("convergence_rtol must be positive and convergence_atol_s_inverse nonnegative")
    _, initial_shift, initial_modes = _mode_corrections(
        initial_corrections, channel.initial_frequencies_hartree, channel.initial_mode_labels,
    )
    spacings, final_shift, final_modes = _mode_corrections(
        final_corrections, channel.final_frequencies_hartree, channel.final_mode_labels,
    )
    gap = channel.gap_00_hartree
    corrected_gap = fsum((gap, final_shift, -initial_shift))
    if not isfinite(corrected_gap):
        raise ValueError("the corrected 0–0 gap exceeds the numerical range")
    model, strength = _fixed_strength(channel)
    harmonic, harmonic_error, harmonic_info = _estimate(
        model, strength, channel.final_frequencies_hartree, gap, broadening, maximum, exclude_uphill,
    )
    corrected, corrected_error, corrected_info = harmonic, harmonic_error, harmonic_info.copy()
    if corrected_gap != gap or not np.array_equal(spacings, channel.final_frequencies_hartree):
        corrected, corrected_error, corrected_info = _estimate(
            model, strength, spacings, corrected_gap, broadening, maximum, exclude_uphill,
        )
    harmonic_info["converged"] = bool(harmonic_error <= atol + rtol * harmonic)
    corrected_info["converged"] = bool(corrected_error <= atol + rtol * corrected)
    diagnostics = {
        "representation": "local energy corrections with full harmonic strengths",
        "initial_state": channel.initial_state,
        "final_state": channel.final_state,
        "initial_vibrational_preparation": "ground_state",
        "exclude_uphill": bool(exclude_uphill),
        "gap_convention": "final minus initial",
        "electronic_gap_hartree": channel.electronic_gap_hartree,
        "harmonic_gap_00_hartree": gap,
        "corrected_gap_00_hartree": corrected_gap,
        "initial_ground_shift_hartree": initial_shift,
        "final_ground_shift_hartree": final_shift,
        "final_phase_spacings_hartree": spacings.tolist(),
        "frequency_match_atol_hartree": _FREQUENCY_ATOL_HARTREE,
        "initial_modes": initial_modes,
        "final_modes": final_modes,
        "broadening": broadening.to_dict(),
        "harmonic": harmonic_info,
        "corrected": corrected_info,
    }
    return EnergyCorrectedNonradiativeResult(
        harmonic, corrected, harmonic_error, corrected_error,
        harmonic_info["converged"] and corrected_info["converged"], diagnostics,
    )
