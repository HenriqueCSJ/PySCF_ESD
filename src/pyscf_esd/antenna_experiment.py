"""Estimates from matched experimental lifetimes and quantum yields."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from numbers import Real

from .antenna_kinetics import _nonnegative_scalar


def _real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be real")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: float, name: str) -> float:
    number = _nonnegative_scalar(value, name)
    if number == 0:
        raise ValueError(f"{name} must be positive")
    return number


def _sigma(value: float | None, name: str) -> float | None:
    return None if value is None else _nonnegative_scalar(value, name)


def _correlation(value: float, first: float | None, second: float | None) -> float:
    rho = _real(value, "correlation")
    if not -1 <= rho <= 1:
        raise ValueError("correlation must be between -1 and 1")
    if rho != 0 and (first is None or second is None):
        raise ValueError("a nonzero correlation requires both input standard uncertainties")
    return rho


def _finite_estimate(value: float) -> float:
    if not isfinite(value):
        raise ValueError("the experimental estimate exceeds the numerical range")
    return value


def _combined_sigma(first: float, second: float, correlation: float) -> float:
    # Arguments are signed sensitivity × input standard uncertainty.
    return _finite_estimate(hypot(first + correlation * second,
                                  sqrt(1 - correlation**2) * second))


@dataclass(frozen=True)
class DonorTransferEstimate:
    paired_lifetime_s: float
    reference_lifetime_s: float
    paired_sigma_s: float | None
    reference_sigma_s: float | None
    correlation: float
    contrast_rate_s: float
    contrast_efficiency: float
    rate_s: float | None
    efficiency: float | None
    rate_sigma_s: float | None
    efficiency_sigma: float | None
    status: str


def estimate_donor_transfer(
    paired_lifetime_s: float,
    reference_lifetime_s: float,
    *,
    paired_sigma_s: float | None = None,
    reference_sigma_s: float | None = None,
    correlation: float = 0.0,
) -> DonorTransferEstimate:
    """Contrast matched donor lifetimes with and without an acceptor.

    The model assumes first-order decay of the same donor state and that adding
    the acceptor leaves the pre-existing decay rates unchanged. Remaining
    processes that alter the lifetime are part of the contrast unless
    independently excluded.

    Standard uncertainties on both lifetimes give first-order uncertainties on
    the signed contrasts. The default correlation treats the inputs as
    independent. Use a zero input uncertainty for a fixed value. If one value
    has unknown uncertainty, keep it unspecified. The status reports the sign
    of the central contrast and does not test statistical significance.
    """
    paired = _positive(paired_lifetime_s, "paired_lifetime_s")
    reference = _positive(reference_lifetime_s, "reference_lifetime_s")
    paired_sigma = _sigma(paired_sigma_s, "paired_sigma_s")
    reference_sigma = _sigma(reference_sigma_s, "reference_sigma_s")
    rho = _correlation(correlation, paired_sigma, reference_sigma)
    contrast_efficiency = _finite_estimate((reference - paired) / reference)
    contrast_rate = _finite_estimate(contrast_efficiency / paired)
    rate_sigma = efficiency_sigma = None
    if paired_sigma is not None and reference_sigma is not None:
        rate_sigma = _combined_sigma(-paired_sigma / paired / paired,
                                     reference_sigma / reference / reference, rho)
        efficiency_sigma = _combined_sigma(-paired_sigma / reference,
                                           (paired / reference) * (reference_sigma / reference), rho)
    positive = contrast_rate > 0
    return DonorTransferEstimate(
        paired, reference, paired_sigma, reference_sigma, rho, contrast_rate, contrast_efficiency,
        contrast_rate if positive else None, contrast_efficiency if positive else None,
        rate_sigma, efficiency_sigma, "positive_contrast" if positive else "unresolved",
    )


@dataclass(frozen=True)
class MetalDecayEstimate:
    method: str
    lifetime_s: float
    lifetime_sigma_s: float | None
    radiative_lifetime_s: float | None
    radiative_lifetime_sigma_s: float | None
    intrinsic_quantum_yield: float
    intrinsic_quantum_yield_sigma: float | None
    correlation: float
    total_rate_s: float
    radiative_rate_s: float
    nonradiative_rate_s: float
    total_rate_sigma_s: float | None
    radiative_rate_sigma_s: float | None
    nonradiative_rate_sigma_s: float | None


def estimate_metal_decay(
    lifetime_s: float,
    *,
    intrinsic_quantum_yield: float | None = None,
    radiative_lifetime_s: float | None = None,
    lifetime_sigma_s: float | None = None,
    intrinsic_quantum_yield_sigma: float | None = None,
    radiative_lifetime_sigma_s: float | None = None,
    correlation: float = 0.0,
) -> MetalDecayEstimate:
    """Split the first-order decay rate of a single emitting metal level.

    Supply its total lifetime and either the intrinsic yield per excitation of
    that level or its radiative lifetime. Optical conditions and emitting
    states must match across inputs. A yield measured under ligand excitation
    requires separate sensitization analysis. A delayed rise, multiple
    lifetimes, or reversible population transfer requires a kinetic model.
    Correlation describes the total lifetime and the chosen second input.
    Standard uncertainties are propagated at first order.
    """
    lifetime = _positive(lifetime_s, "lifetime_s")
    lifetime_sigma = _sigma(lifetime_sigma_s, "lifetime_sigma_s")
    if (intrinsic_quantum_yield is None) == (radiative_lifetime_s is None):
        raise ValueError("provide either intrinsic_quantum_yield or radiative_lifetime_s")
    total_rate = _finite_estimate(1 / lifetime)
    total_sigma = None if lifetime_sigma is None else _finite_estimate(lifetime_sigma / lifetime / lifetime)
    radiative_sigma = nonradiative_sigma = None

    if intrinsic_quantum_yield is not None:
        if radiative_lifetime_sigma_s is not None:
            raise ValueError("radiative_lifetime_sigma_s requires radiative_lifetime_s")
        method = "intrinsic_quantum_yield"
        intrinsic = _nonnegative_scalar(intrinsic_quantum_yield, "intrinsic_quantum_yield")
        if intrinsic > 1:
            raise ValueError("intrinsic_quantum_yield must be a fraction between zero and one")
        yield_sigma = _sigma(intrinsic_quantum_yield_sigma, "intrinsic_quantum_yield_sigma")
        rho = _correlation(correlation, lifetime_sigma, yield_sigma)
        radiative = intrinsic * total_rate
        nonradiative = (1 - intrinsic) * total_rate
        if total_sigma is not None and yield_sigma is not None:
            from_yield = yield_sigma / lifetime
            radiative_sigma = _combined_sigma(-intrinsic * total_sigma, from_yield, rho)
            nonradiative_sigma = _combined_sigma(-(1 - intrinsic) * total_sigma, -from_yield, rho)
    else:
        if intrinsic_quantum_yield_sigma is not None:
            raise ValueError("intrinsic_quantum_yield_sigma requires intrinsic_quantum_yield")
        method = "radiative_lifetime"
        radiative_lifetime_s = _positive(radiative_lifetime_s, "radiative_lifetime_s")
        if radiative_lifetime_s < lifetime:
            raise ValueError("radiative lifetime cannot be shorter than the total lifetime")
        radiative_lifetime_sigma_s = _sigma(radiative_lifetime_sigma_s, "radiative_lifetime_sigma_s")
        rho = _correlation(correlation, lifetime_sigma, radiative_lifetime_sigma_s)
        intrinsic = lifetime / radiative_lifetime_s
        radiative = 1 / radiative_lifetime_s
        nonradiative = ((radiative_lifetime_s - lifetime) / radiative_lifetime_s) * total_rate
        yield_sigma = None
        if radiative_lifetime_sigma_s is not None:
            from_radiative_lifetime = radiative_lifetime_sigma_s / radiative_lifetime_s
            radiative_sigma = _finite_estimate(from_radiative_lifetime / radiative_lifetime_s)
            if total_sigma is not None:
                nonradiative_sigma = _combined_sigma(-total_sigma, radiative_sigma, rho)
                yield_sigma = _combined_sigma(lifetime_sigma / radiative_lifetime_s,
                                              -intrinsic * from_radiative_lifetime, rho)
    return MetalDecayEstimate(
        method, lifetime, lifetime_sigma, radiative_lifetime_s, radiative_lifetime_sigma_s,
        intrinsic, yield_sigma, rho, total_rate, radiative, nonradiative,
        total_sigma, radiative_sigma, nonradiative_sigma,
    )


@dataclass(frozen=True)
class SensitizationEstimate:
    ligand_excited_metal_quantum_yield: float
    directly_excited_metal_quantum_yield: float
    ligand_excited_sigma: float | None
    directly_excited_sigma: float | None
    correlation: float
    apparent_efficiency: float
    efficiency: float | None
    efficiency_sigma: float | None
    status: str


def estimate_sensitization(
    ligand_excited_metal_quantum_yield: float,
    directly_excited_metal_quantum_yield: float,
    *,
    ligand_excited_sigma: float | None = None,
    directly_excited_sigma: float | None = None,
    correlation: float = 0.0,
) -> SensitizationEstimate:
    """Compare metal yield per absorbed ligand photon and per direct excitation.

    The ratio assumes that both experiments populate the same emitting level
    with the same intrinsic radiative branching and that the direct reference
    prepares that level quantitatively. Supply fractional quantum yields and
    a positive direct-excitation reference. An out-of-range input or ratio
    gives an apparent value only. Standard uncertainties on both input
    yields give a first-order uncertainty on the signed ratio.
    """
    ligand = _real(ligand_excited_metal_quantum_yield, "ligand_excited_metal_quantum_yield")
    direct = _positive(directly_excited_metal_quantum_yield, "directly_excited_metal_quantum_yield")
    ligand_sigma = _sigma(ligand_excited_sigma, "ligand_excited_sigma")
    direct_sigma = _sigma(directly_excited_sigma, "directly_excited_sigma")
    rho = _correlation(correlation, ligand_sigma, direct_sigma)
    ratio = _finite_estimate(ligand / direct)
    physical = direct <= 1 and 0 <= ratio <= 1
    sigma = None
    if ligand_sigma is not None and direct_sigma is not None:
        sigma = _combined_sigma(ligand_sigma / direct, -ratio * (direct_sigma / direct), rho)
    return SensitizationEstimate(ligand, direct, ligand_sigma, direct_sigma, rho, ratio,
                                 ratio if physical else None, sigma,
                                 "physical_ratio" if physical else "apparent_ratio")


@dataclass(frozen=True)
class MetalBrightnessEstimate:
    wavelength_nm: float
    molar_absorptivity_l_mol_inverse_cm_inverse: float
    metal_quantum_yield: float
    molar_absorptivity_sigma_l_mol_inverse_cm_inverse: float | None
    metal_quantum_yield_sigma: float | None
    correlation: float
    brightness_l_mol_inverse_cm_inverse: float
    brightness_sigma_l_mol_inverse_cm_inverse: float | None


def estimate_metal_brightness(
    wavelength_nm: float,
    molar_absorptivity_l_mol_inverse_cm_inverse: float,
    metal_quantum_yield: float,
    *,
    molar_absorptivity_sigma_l_mol_inverse_cm_inverse: float | None = None,
    metal_quantum_yield_sigma: float | None = None,
    correlation: float = 0.0,
) -> MetalBrightnessEstimate:
    """Multiply molar absorptivity by metal photon yield at one excitation wavelength.

    Both measurements must refer to the same sample and excitation conditions.
    Supply the yield as a fraction of absorbed photons giving metal emission
    in the one-photon model. The brightness and its standard uncertainty have
    the units of molar absorptivity, L mol⁻¹ cm⁻¹. Correlation applies to
    absorptivity and yield. Give both input standard uncertainties to
    propagate the brightness uncertainty at first order.
    """
    wavelength = _positive(wavelength_nm, "wavelength_nm")
    absorptivity = _nonnegative_scalar(molar_absorptivity_l_mol_inverse_cm_inverse,
                                      "molar_absorptivity_l_mol_inverse_cm_inverse")
    quantum_yield = _nonnegative_scalar(metal_quantum_yield, "metal_quantum_yield")
    if quantum_yield > 1:
        raise ValueError("metal_quantum_yield must be a fraction between zero and one")
    absorptivity_sigma = _sigma(molar_absorptivity_sigma_l_mol_inverse_cm_inverse,
                                "molar_absorptivity_sigma_l_mol_inverse_cm_inverse")
    yield_sigma = _sigma(metal_quantum_yield_sigma, "metal_quantum_yield_sigma")
    rho = _correlation(correlation, absorptivity_sigma, yield_sigma)
    brightness_sigma = None
    if absorptivity_sigma is not None and yield_sigma is not None:
        brightness_sigma = _combined_sigma(quantum_yield * absorptivity_sigma,
                                           absorptivity * yield_sigma, rho)
    return MetalBrightnessEstimate(
        wavelength, absorptivity, quantum_yield, absorptivity_sigma, yield_sigma, rho,
        absorptivity * quantum_yield, brightness_sigma,
    )
