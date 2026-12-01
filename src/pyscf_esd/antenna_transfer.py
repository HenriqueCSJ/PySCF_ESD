"""Golden-rule antenna transfer from prepared electronic and vibrational inputs."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from math import fsum, isfinite, pi, sqrt
from numbers import Complex, Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._harmonic_golden_rule import HarmonicBroadening, HarmonicPreparation, _run_rate
from .harmonic import _real_array
from .isc import ISCChannel
from .spectral_properties import HARTREE_TO_EV, _ATOMIC_TIME_S


_RATE_FACTOR_EV = 2 * pi / (HARTREE_TO_EV * _ATOMIC_TIME_S)


def _real_scalar(value, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be real")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def golden_rule_transfer_rate(coupling_ev: complex, fcwd_ev_inverse: float) -> float:
    """Return 2π |H|² FCWD / ℏ in s⁻¹ for one directed, resolved channel.

    Supply one complex electronic matrix element or its magnitude in eV, and
    a nonnegative Franck–Condon weighted density in eV⁻¹. The total amplitude
    includes any coherent contributions to the same initial and final state.
    """
    if not isinstance(coupling_ev, Complex) or isinstance(coupling_ev, (bool, np.bool_)):
        raise TypeError("coupling_ev must be a real or complex scalar")
    coupling = complex(coupling_ev)
    if not isfinite(coupling.real) or not isfinite(coupling.imag):
        raise ValueError("coupling_ev must be finite")
    fcwd = _real_scalar(fcwd_ev_inverse, "fcwd_ev_inverse")
    if fcwd < 0:
        raise ValueError("fcwd_ev_inverse must be nonnegative")
    if not fcwd or not coupling:
        return 0.
    amplitude = sqrt(_RATE_FACTOR_EV) * sqrt(fcwd) * abs(coupling)
    rate = amplitude * amplitude
    if not isfinite(rate):
        raise ValueError("the transfer rate exceeds the numerical range")
    return rate


@dataclass(frozen=True)
class TransferChannel:
    """One transfer from a donor to a distinct, resolved acceptor substate.

    If supplied, gap_ev records the donor-minus-acceptor electronic gap.
    The prepared FCWD is the density at resonance for this direction.
    """

    donor: str
    acceptor: str
    coupling_ev: complex
    fcwd_ev_inverse: float
    gap_ev: float | None = None
    rate_s_inverse: float = field(init=False)

    def __post_init__(self) -> None:
        if any(not isinstance(label, str) or not label.strip() for label in (self.donor, self.acceptor)):
            raise ValueError("donor and acceptor must be nonempty state labels")
        if self.donor == self.acceptor:
            raise ValueError("donor and acceptor must be distinct resolved states")
        if self.gap_ev is not None:
            object.__setattr__(self, "gap_ev", _real_scalar(self.gap_ev, "gap_ev"))
        rate = golden_rule_transfer_rate(self.coupling_ev, self.fcwd_ev_inverse)
        object.__setattr__(self, "rate_s_inverse", rate)


def _rates_by_donor(channels: Iterable[TransferChannel]) -> dict[str, dict[str, float]]:
    rates: dict[str, dict[str, float]] = {}
    for channel in channels:
        if not isinstance(channel, TransferChannel):
            raise TypeError("channels must contain TransferChannel instances")
        acceptors = rates.setdefault(channel.donor, {})
        if channel.acceptor in acceptors:
            raise ValueError(f"duplicate transfer channel {channel.donor!r} → {channel.acceptor!r}")
        acceptors[channel.acceptor] = channel.rate_s_inverse
    if not rates:
        raise ValueError("at least one transfer channel is required")
    return rates


def sum_transfer_rates(channels: Iterable[TransferChannel]) -> float:
    """Sum rates to distinct incoherent acceptor substates of a single donor."""
    rates = _rates_by_donor(channels)
    if len(rates) != 1:
        raise ValueError("summing acceptor rates requires a single donor")
    return fsum(next(iter(rates.values())).values())


def average_transfer_rates(
    channels: Iterable[TransferChannel],
    donor_weights: Mapping[str, float],
) -> float:
    """Return the transfer flux per excitation for a prepared donor mixture.

    Supply an explicit normalized population for every donor in channels.
    This gives the rate at that composition. Evolve donors separately when
    their populations change relative to one another.
    """
    rates = _rates_by_donor(channels)
    if not isinstance(donor_weights, Mapping) or rates.keys() != donor_weights.keys():
        raise ValueError("donor_weights must specify each channel donor")
    weights = {donor: _real_scalar(weight, "donor weight") for donor, weight in donor_weights.items()}
    total = fsum(weights.values())
    if any(weight < 0 for weight in weights.values()) or abs(total - 1.) > 1e-12:
        raise ValueError("donor weights must be nonnegative and sum to one")
    return fsum(
        (weights[donor] / total) * rate
        for donor, acceptors in rates.items()
        for rate in acceptors.values()
    )


def _normalized_profile(
    energy_ev: ArrayLike,
    signal: ArrayLike,
    name: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    energy = _real_array(energy_ev, f"{name} energy grid")
    intensity = _real_array(signal, f"{name} intensity")
    if energy.ndim != 1 or energy.size < 2 or intensity.shape != energy.shape:
        raise ValueError(f"{name} needs at least two matching one-dimensional energy and intensity samples")
    with np.errstate(over="ignore"):
        widths = np.diff(energy)
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0):
        raise ValueError(f"{name} energy grid must have finite, strictly increasing intervals")
    if np.any(intensity < 0) or not np.any(intensity > 0):
        raise ValueError(f"{name} intensity must be nonnegative with positive area")
    scaled = intensity / intensity.max()
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        area = float(widths @ (.5 * scaled[:-1] + .5 * scaled[1:]))
        density = scaled / area
    if not isfinite(area) or area <= 0 or not np.all(np.isfinite(density)):
        raise ValueError(f"{name} profile area or density exceeds the numerical range")
    return energy, density


def sampled_spectral_overlap(
    donor_energy_ev: ArrayLike,
    donor_emission: ArrayLike,
    acceptor_energy_ev: ArrayLike,
    acceptor_absorption: ArrayLike,
) -> float:
    """Integrate the product of separately normalized profiles in eV⁻¹.

    Supply energy-domain donor emission and acceptor absorption profiles on
    the same energy reference. Signals may have arbitrary positive scales.
    Each profile is linear between samples and zero outside the supplied
    window. The overlap represents an FCWD for compatible vibronic profiles
    and an energy-independent electronic coupling. Convert axes, densities,
    and optical intensity factors as needed when preparing the inputs.
    """
    donor_energy, donor = _normalized_profile(donor_energy_ev, donor_emission, "donor emission")
    acceptor_energy, acceptor = _normalized_profile(acceptor_energy_ev, acceptor_absorption, "acceptor absorption")
    lower, upper = max(donor_energy[0], acceptor_energy[0]), min(donor_energy[-1], acceptor_energy[-1])
    if lower >= upper:
        return 0.
    grid = np.unique(np.r_[
        lower, upper,
        donor_energy[(lower < donor_energy) & (donor_energy < upper)],
        acceptor_energy[(lower < acceptor_energy) & (acceptor_energy < upper)],
    ])
    donor = np.interp(grid, donor_energy, donor)
    acceptor = np.interp(grid, acceptor_energy, acceptor)
    # Integrate the product of two linear functions as a quadratic on each
    # interval. Multiplying by the interval before combining the densities
    # keeps narrow peaks within the precision of floating-point arithmetic.
    widths = np.diff(grid)
    left = widths * donor[:-1] / 6.
    right = widths * donor[1:] / 6.
    integral = fsum(
        left * acceptor[:-1] * 2. + left * acceptor[1:]
        + right * acceptor[:-1] + right * acceptor[1:] * 2.
    )
    if not isfinite(integral):
        raise ValueError("the spectral overlap exceeds the numerical range")
    return integral


@dataclass(frozen=True)
class HarmonicFCWDResult:
    """A resolved harmonic density and its convergence estimate, both per eV."""

    fcwd_ev_inverse: float
    error_ev_inverse: float
    gap_ev: float
    gap_00_ev: float
    diagnostics: dict

    def to_dict(self) -> dict:
        return asdict(self)


def harmonic_fcwd(
    donor_frequencies_hartree: ArrayLike,
    acceptor_frequencies_hartree: ArrayLike,
    *,
    gap_ev: float,
    broadening: HarmonicBroadening,
    rotation: ArrayLike | None = None,
    shift_au: ArrayLike | None = None,
    preparation: HarmonicPreparation = HarmonicPreparation(),
    method: Literal["correlation", "explicit"] = "correlation",
    initial_max_quanta: int = 0,
    final_max_quanta: int = 5,
    max_overlaps: int = 250_000,
    time_step_inverse_cm: float | None = None,
    time_window_inverse_cm: float | None = None,
    max_time_points: int = 100_001,
    max_projection_states: int = 4096,
    convergence_rtol: float = 0.005,
    convergence_atol_ev_inverse: float = 0.,
) -> HarmonicFCWDResult:
    """Evaluate the FCWD of a directed pair of prepared harmonic surfaces.

    The electronic-minima gap in eV is donor minus acceptor, before the
    zero-point correction. The accepting coordinates satisfy Q_a = J Q_d + K
    with K in sqrt(electron mass) * bohr. Broadening takes a Gaussian sigma
    or Lorentzian HWHM in cm⁻¹. Preparation applies to the donor vibrations.
    The density must be positive and resolved above its numerical error.
    """
    gap = _real_scalar(gap_ev, "gap_ev")
    atol = _real_scalar(convergence_atol_ev_inverse, "convergence_atol_ev_inverse")
    if not isinstance(preparation, HarmonicPreparation) or not isinstance(broadening, HarmonicBroadening):
        raise TypeError("expected a HarmonicPreparation and HarmonicBroadening")
    # Use the existing harmonic state-pair validation and a 1 eV Condon
    # probe to obtain a density from the common IC/ISC sum.
    pair = ISCChannel(
        donor_frequencies_hartree,
        acceptor_frequencies_hartree,
        electronic_gap_hartree=-gap / HARTREE_TO_EV,
        soc_hartree=[1. / HARTREE_TO_EV],
        spin_basis=("condon",),
        initial_state="donor",
        final_state="acceptor",
        rotation=rotation,
        shift_au=shift_au,
    )
    rate, converged, checks = _run_rate(
        pair, preparation, broadening, pair._operator(), method=method,
        initial_max_quanta=initial_max_quanta, final_max_quanta=final_max_quanta,
        max_overlaps=max_overlaps, time_step_inverse_cm=time_step_inverse_cm,
        time_window_inverse_cm=time_window_inverse_cm, max_time_points=max_time_points,
        max_projection_states=max_projection_states, convergence_rtol=convergence_rtol,
        convergence_atol_s_inverse=atol * _RATE_FACTOR_EV,
    )
    density = float(rate[-1, 0] / _RATE_FACTOR_EV)
    error = float(checks["convergence_error_s_inverse"][-1][0] / _RATE_FACTOR_EV)
    if not converged or density <= error:
        raise ValueError(
            f"harmonic FCWD was not resolved (density {density:.6g} ± {error:.6g} eV⁻¹)"
        )
    return HarmonicFCWDResult(
        density, error, gap, -pair.gap_00_hartree * HARTREE_TO_EV,
        {
            "method": method,
            "preparation": preparation.to_dict(),
            "broadening": broadening.to_dict(),
            "probe_coupling_ev": 1.,
            "harmonic_solver": checks,
        },
    )
