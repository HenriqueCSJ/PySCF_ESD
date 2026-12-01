"""Experimental all-line moments from the thermal harmonic FC/HT trace."""

from dataclasses import dataclass
from math import factorial, isfinite, log

import numpy as np
from numpy.typing import ArrayLike

from .spectral_properties import HARTREE_TO_WAVENUMBER, _EINSTEIN_A_FACTOR, _HARTREE_TO_JOULE, _lifetime_s
from .thermal_separable import _Process, _absolute_harmonic_characteristic, _scaled_strength, _thermal_direction

_ORDERS = np.arange(5)
_FACTORIALS = np.array([factorial(order) for order in _ORDERS])
_EPS = np.finfo(float).eps
_MIN_NORMAL = np.finfo(float).tiny
_MIN_FLOAT = float(np.nextafter(0.0, 1.0))


@dataclass(frozen=True)
class HarmonicTraceMoment:
    """A single moment in squared dipole atomic units times Hartree to ``order``.

    ``all_line_moment`` includes signed photon energies. The tail field bounds
    the magnitude removed by clipping energies E <= 0. The analytical tail
    inequality uses numerically evaluated traces. Both error estimates include
    empirical floating-point allowances.
    """

    order: int
    all_line_moment: float
    numerical_error_estimate: float
    nonpositive_tail_upper_bound: float
    positive_photon_error_estimate: float
    positive_photon_moment: float | None


@dataclass(frozen=True)
class HarmonicTraceMoments:
    """Moments indexed by order 0 through 4 and available physical observables."""

    process: _Process
    temperature_kelvin: float
    relative_tolerance: float
    moments: tuple[HarmonicTraceMoment, ...]
    photon_origin_00_hartree: float | None = None

    def _observable(self, order: int, process: _Process, factor: float) -> float | None:
        value = self.moments[order].positive_photon_moment
        if self.process != process or value is None:
            return None
        return _scaled_strength(value, factor)

    @property
    def population_weighted_oscillator_strength(self) -> float | None:
        return self._observable(1, "absorption", 2 / 3)

    @property
    def population_weighted_einstein_a_s_inverse(self) -> float | None:
        return self._observable(3, "emission", _EINSTEIN_A_FACTOR)

    @property
    def population_weighted_radiant_power_w(self) -> float | None:
        return self._observable(4, "emission", _EINSTEIN_A_FACTOR * _HARTREE_TO_JOULE)

    @property
    def physical_properties(self) -> dict:
        """Unbroadened all-line and qualified positive-photon moments of the thermal trace."""
        rows = {}
        for moment in self.moments:
            tail = moment.nonpositive_tail_upper_bound
            error = moment.positive_photon_error_estimate
            rows[f"M{moment.order}"] = {
                "units": f"(e bohr)^2 hartree^{moment.order}",
                "all_line_moment": moment.all_line_moment,
                "numerical_error_estimate": moment.numerical_error_estimate,
                "nonpositive_tail_upper_bound": tail if isfinite(tail) else None,
                "positive_photon_error_estimate": error if isfinite(error) else None,
                "positive_photon_moment": moment.positive_photon_moment,
                "status": ("within_requested_tolerance" if moment.positive_photon_moment is not None
                           else "withheld_relative_tolerance"),
            }
        report = {
            "model_used": "harmonic_trace_moments",
            "process": self.process,
            "temperature_kelvin": self.temperature_kelvin,
            "photon_origin_00_hartree": self.photon_origin_00_hartree,
            "relative_tolerance": self.relative_tolerance,
            "line_scope": "Unbroadened thermal harmonic FC/HT trace over all vibrational quanta. "
                          "All-line moments include zero and negative photon energies. "
                          "Positive-photon moments use E > 0.",
            "error_interpretation": "The cutoff and numerical error estimates apply separately to each order "
                                    "and include empirical roundoff allowances. A null error or tail bound "
                                    "means a finite estimate was unavailable. Derived quantities require "
                                    "a qualified moment and a representable unit conversion.",
            "moments": rows,
        }
        if self.process == "absorption":
            report["population_weighted_oscillator_strength_sum"] = self.population_weighted_oscillator_strength
        else:
            rate = self.population_weighted_einstein_a_s_inverse
            report.update(
                vacuum_radiative_rate_s_inverse=rate,
                vacuum_radiative_lifetime_s=None if rate is None else _lifetime_s(rate),
                vacuum_radiant_power_w_per_excited_molecule=self.population_weighted_radiant_power_w,
            )
        return report


def _qualified_value(value, error, tolerance):
    # Using a lower estimate for the denominator controls relative accuracy
    # even when removing the nonpositive tail can reduce an even moment.
    lower = value - error
    if error == 0 or (lower > 0 and error <= tolerance * lower):
        return float(value)
    return None


def _finite_support_moments(energy, strength, tolerance):
    weighted = np.empty((len(energy), len(_ORDERS)))
    weighted[:, 0] = strength
    with np.errstate(over="ignore", invalid="ignore"):
        for order in range(1, len(_ORDERS)):
            weighted[:, order] = energy * weighted[:, order - 1]
        absolute = np.abs(weighted).sum(axis=0)
    if not np.all(np.isfinite(absolute)):
        raise ValueError("harmonic trace moments exceed the numerical range")
    positive = energy > 0
    all_line = weighted.sum(axis=0)
    positive_line = weighted[positive].sum(axis=0)
    tail = np.sum(np.abs(weighted[~positive]), axis=0)
    roundoff = 8 * _EPS * max(1, len(energy))
    error = roundoff * absolute
    positive_error = roundoff * positive_line
    if np.any(positive & (strength > 0)):
        positive_error = np.maximum(positive_error, _MIN_FLOAT)
    if np.any((energy < 0) & (strength > 0)):
        tail = np.maximum(tail, _MIN_FLOAT)
    return tuple(
        HarmonicTraceMoment(
            order, float(all_line[order]), float(error[order]), float(tail[order] * (1 + roundoff)),
            float(positive_error[order]), _qualified_value(positive_line[order], positive_error[order], tolerance),
        )
        for order in range(len(_ORDERS))
    )


def _contour_moments(harmonic, strength, offset_cm):
    # Keep the same scale for the two radii and take derivatives of the full
    # photon-energy transform, including offset and the vibrational ZPE.
    scale_cm = max(float(np.max(np.abs(harmonic.energy))), abs(offset_cm), abs(harmonic.zero_point))
    with np.errstate(over="ignore", invalid="ignore"):
        units = strength * (scale_cm / HARTREE_TO_WAVENUMBER)**_ORDERS
    if not np.all(np.isfinite(units)) or np.any(units == 0):
        raise ValueError("harmonic trace moment scales exceed the numerical range")

    for radius in 0.5**np.arange(20):
        outer = 2 * radius / scale_cm
        log_max = np.maximum(
            harmonic.log_moment(outer, quadratic_margin=np.sqrt(_EPS)) + outer * offset_cm,
            harmonic.log_moment(-outer, quadratic_margin=np.sqrt(_EPS)) - outer * offset_cm,
        )
        if log_max <= 4:
            break
    else:
        raise ValueError("could not find a convergent differentiation contour for the harmonic trace")

    count = 64
    phases = np.exp(2j * np.pi / count * np.arange(count))
    inner_radius = 0.75 * radius
    times = (np.array([radius, inner_radius])[:, None] * phases / scale_cm).ravel()
    with np.errstate(over="ignore", invalid="ignore"):
        samples = (harmonic.transform(times) * np.exp(-1j * offset_cm * times)).reshape(2, count)
    if not np.all(np.isfinite(samples)):
        raise ValueError("the shifted harmonic trace exceeds the numerical range")
    multiplier = _FACTORIALS / (-1j * radius)**_ORDERS
    fine = np.fft.fft(samples[0])[:len(_ORDERS)] / count * multiplier
    coarse = np.fft.fft(samples[0, ::2])[:len(_ORDERS)] / (count // 2) * multiplier
    inner = np.fft.fft(samples[1])[:len(_ORDERS)] / count * (_FACTORIALS / (-1j * inner_radius)**_ORDERS)

    # Cauchy bounds the root-of-unity alias terms c_(p+kN) by the maximum
    # transform on the outer circle; positivity bounds that maximum by the
    # larger real Laplace transform on the two ends of the radius interval.
    alias_ratio = 0.5**count
    alias_error = np.exp(log_max) * abs(multiplier) * 0.5**_ORDERS * alias_ratio / (1 - alias_ratio)
    closure_error = abs(np.expm1(harmonic.log_moment(0.0)))
    relative_noise = max(32 * _EPS * (len(harmonic.energy) + 1), closure_error)
    sample_error = relative_noise * abs(multiplier) * np.max(abs(samples))
    error = units * (np.maximum.reduce((abs(fine - coarse), abs(fine - inner), abs(fine.imag)))
                     + alias_error + sample_error)
    all_line = units * fine.real
    all_line[0] = strength  # Thermal dipole closure gives M0 directly.
    error[0] = relative_noise * strength
    if not np.all(np.isfinite(all_line)) or not np.all(np.isfinite(error)):
        raise ValueError("harmonic trace moments exceed the numerical range")
    return all_line, np.maximum(error, _MIN_FLOAT)


def _nonpositive_tail_bounds(harmonic, strength, offset_cm):
    # For s>0 and E<=0, |E|^p <= (p/(e*s))^p exp(-sE).
    # p=0 uses 1 <= exp(-sE), including the zero-energy line.
    log_strength = log(strength)
    log_bounds = np.array([log_strength, np.inf, np.inf, np.inf, np.inf])
    powers = _ORDERS[1:]
    scale_cm = np.max(abs(harmonic.energy))
    closure_log_error = abs(harmonic.log_moment(0.0))
    for parameter in np.geomspace(1 / 32, 16, 48) / scale_cm:
        log_harmonic = harmonic.log_moment(-parameter, quadratic_margin=np.sqrt(_EPS))
        if not isfinite(log_harmonic):
            break
        shift = parameter * offset_cm
        # Keep the full photon origin in the tilt. The small log allowance is
        # numerical and the inequality itself holds in exact arithmetic.
        log_tilt = log_strength + log_harmonic - shift
        log_tilt += closure_log_error + 64 * _EPS * (len(harmonic.energy) + abs(log_harmonic) + abs(shift) + 1)
        log_bounds[0] = min(log_bounds[0], log_tilt)
        log_weights = powers * (np.log(powers) - 1 - log(parameter) - log(HARTREE_TO_WAVENUMBER))
        log_bounds[1:] = np.minimum(log_bounds[1:], log_tilt + log_weights)
    with np.errstate(over="ignore", under="ignore"):
        return np.nextafter(np.exp(log_bounds), np.inf)


def harmonic_trace_moments(
    initial_frequencies_hartree: ArrayLike,
    final_frequencies_hartree: ArrayLike,
    *,
    gap_00_hartree: float,
    transition_dipole_au: ArrayLike,
    dipole_derivatives_au: ArrayLike | None = None,
    rotation: ArrayLike | None = None,
    shift_au: ArrayLike | None = None,
    process: _Process = "absorption",
    temperature_kelvin: float = 0.0,
    relative_tolerance: float = 1e-6,
) -> HarmonicTraceMoments:
    """Evaluate unbroadened harmonic FC/linear HT moments without a stick basis.

    Use the same coordinate, signed final-minus-initial 0–0 gap, and dipole
    conventions as :func:`thermal_harmonic_spectrum`. The all-line measure
    includes every thermal vibrational transition, even at energies E <= 0.

    Physical moments and derived observables are optional. They are withheld
    when the order-specific cutoff bound plus estimated differentiation error
    fails the requested relative tolerance. Derived observables also require
    a representable unit conversion. Finite-support cases clip the
    exact harmonic origin and HT sidebands directly. The contour estimate uses
    node-count and radius refinement, an analytical aliasing formula, and a
    floating-point allowance. The result does not certify numerical accuracy.
    """
    sign, thermal_energy = _thermal_direction(process, temperature_kelvin)
    if not isfinite(gap_00_hartree):
        raise ValueError("gap_00_hartree must be finite")
    if not isfinite(relative_tolerance) or not 0 < relative_tolerance < 1:
        raise ValueError("relative_tolerance must lie strictly between zero and one")
    harmonic, strength = _absolute_harmonic_characteristic(
        initial_frequencies_hartree, final_frequencies_hartree, transition_dipole_au,
        dipole_derivatives_au, rotation, shift_au, thermal_energy, sign,
    )
    if strength < _MIN_NORMAL and (np.any(transition_dipole_au)
                                   or (dipole_derivatives_au is not None and np.any(dipole_derivatives_au))):
        raise ValueError("thermal dipole closure is below the normal floating-point range")
    origin = sign * gap_00_hartree
    if strength == 0:
        moments = _finite_support_moments(np.zeros(1), np.zeros(1), relative_tolerance)
    elif harmonic.sidebands is not None:
        moments = _finite_support_moments(
            origin + harmonic.sidebands.offset_hartree, harmonic.sidebands.strength, relative_tolerance,
        )
    elif not harmonic.energy.size:
        moments = _finite_support_moments(np.array([origin]), np.array([strength]), relative_tolerance)
    else:
        offset_cm = origin * HARTREE_TO_WAVENUMBER - harmonic.zero_point
        all_line, numerical_error = _contour_moments(harmonic, strength, offset_cm)
        no_positive = thermal_energy == 0 and sign == -1 and origin <= 0
        if thermal_energy == 0 and sign == 1 and origin >= 0:
            # Cold absorption can only gain final vibrational energy. The
            # origin at zero, if present, still contributes to the p=0 tail.
            tail = np.zeros_like(all_line)
            if origin == 0:
                tail[0] = _nonpositive_tail_bounds(harmonic, strength, offset_cm)[0]
        else:
            tail = _nonpositive_tail_bounds(harmonic, strength, offset_cm)
        positive_error = np.zeros_like(all_line) if no_positive else numerical_error + tail
        moments = tuple(
            HarmonicTraceMoment(
                order, float(all_line[order]), float(numerical_error[order]), float(tail[order]),
                float(positive_error[order]),
                0.0 if no_positive else _qualified_value(all_line[order], positive_error[order], relative_tolerance),
            )
            for order in range(len(_ORDERS))
        )
    return HarmonicTraceMoments(process, temperature_kelvin, relative_tolerance, moments, float(origin))
