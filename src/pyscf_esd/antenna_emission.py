"""Resolved electric- and magnetic-dipole emission from supplied line data."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike

from .harmonic import _amplitude_array
from .spectral_properties import (
    HARTREE_TO_WAVENUMBER, _EINSTEIN_A_FACTOR, _FINE_STRUCTURE_CONSTANT, _HARTREE_TO_JOULE,
)


# NIST uses (e a0)^2 for E1 and mu_B^2 for M1. In those units the vacuum
# rate ratio for equal strengths is [mu_B / (c e a0)]^2 = (alpha / 2)^2.
_MAGNETIC_EINSTEIN_A_FACTOR = _EINSTEIN_A_FACTOR * (_FINE_STRUCTURE_CONSTANT / 2) ** 2


def _nonnegative(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


def _moment_strength(moment: ArrayLike | None, name: str) -> float | None:
    if moment is None:
        return None
    vector = _amplitude_array(moment, name)
    if vector.shape != (3,):
        raise ValueError(f"{name} must provide one three-component Cartesian transition moment")
    return float(np.vdot(vector, vector).real)


@dataclass(frozen=True)
class EmissionLine:
    """Spontaneous dipole emission for an independently specified Stark or multiplet line.

    The wavenumber is the positive photon energy in inverse centimetres. The
    source is the emitting state and the target is the receiving state. A
    target of None represents a sink outside the population model.

    Electric strength is the squared length-gauge moment in (e a0)^2 and
    magnetic strength is in squared Bohr magnetons. Each is summed over the
    three Cartesian components. For unresolved strengths summed over initial states,
    explicitly supply their number as upper_degeneracy to obtain the mean
    rate per initial state. Such strengths must use the supplied line energy.
    There is no interpolation among multiplets. A strength of zero represents
    a known vanishing component. The total uses the components supplied.

    Vacuum Einstein A coefficients integrate over directions and polarizations.
    Each medium factor multiplies its component's vacuum rate. Supply factors
    appropriate to the optical and local-field model. A measured_rate_s
    is a directly supplied rate per initial state under the conditions of
    the measurement. Use either a measured rate or the transition strengths.
    """

    source: str
    target: str | None
    photon_wavenumber_cm_inverse: float
    _: KW_ONLY
    photon_band: str | None = None
    electric_strength_ea0_squared: float | None = None
    magnetic_strength_mu_b_squared: float | None = None
    upper_degeneracy: int = 1
    electric_medium_factor: float = 1.0
    magnetic_medium_factor: float = 1.0
    measured_rate_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("source", "target", "photon_band"):
            label = getattr(self, name)
            if label is None and name != "source":
                continue
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.source == self.target:
            raise ValueError("a resolved emission line requires distinct upper and lower states")
        for name in ("photon_wavenumber_cm_inverse", "electric_strength_ea0_squared",
                     "magnetic_strength_mu_b_squared", "electric_medium_factor",
                     "magnetic_medium_factor", "measured_rate_s"):
            value = getattr(self, name)
            if value is not None or name in ("photon_wavenumber_cm_inverse",
                                            "electric_medium_factor", "magnetic_medium_factor"):
                object.__setattr__(self, name, _nonnegative(value, name))
        if self.photon_wavenumber_cm_inverse <= 0:
            raise ValueError("photon_wavenumber_cm_inverse must be positive")
        if (isinstance(self.upper_degeneracy, (bool, np.bool_))
                or not isinstance(self.upper_degeneracy, Integral) or self.upper_degeneracy < 1):
            raise ValueError("upper_degeneracy must be a positive integer")
        object.__setattr__(self, "upper_degeneracy", int(self.upper_degeneracy))
        has_strength = self.electric_strength_ea0_squared is not None or self.magnetic_strength_mu_b_squared is not None
        if self.measured_rate_s is not None:
            if has_strength:
                raise ValueError("a measured rate cannot be combined with dipole strengths")
            if self.upper_degeneracy != 1 or (self.electric_medium_factor, self.magnetic_medium_factor) != (1, 1):
                raise ValueError("a measured rate already includes its state and medium convention")
        elif not has_strength:
            raise ValueError("provide a measured rate or at least one dipole strength")
        try:
            rates = (self.vacuum_rate_s, self.rate_s)
        except OverflowError as exc:
            raise ValueError("emission rates exceed the numerical range") from exc
        if any(rate is not None and not isfinite(rate) for rate in rates):
            raise ValueError("emission rates exceed the numerical range")

    @classmethod
    def from_moments(
        cls,
        source: str,
        target: str | None,
        photon_wavenumber_cm_inverse: float,
        *,
        electric_moment_ea0: ArrayLike | None = None,
        magnetic_moment_mu_b: ArrayLike | None = None,
        photon_band: str | None = None,
        electric_medium_factor: float = 1.0,
        magnetic_medium_factor: float = 1.0,
    ) -> EmissionLine:
        """Convert Cartesian SOC-mixed moments for a single initial and final state."""
        return cls(
            source, target, photon_wavenumber_cm_inverse, photon_band=photon_band,
            electric_strength_ea0_squared=_moment_strength(electric_moment_ea0, "electric_moment_ea0"),
            magnetic_strength_mu_b_squared=_moment_strength(magnetic_moment_mu_b, "magnetic_moment_mu_b"),
            electric_medium_factor=electric_medium_factor, magnetic_medium_factor=magnetic_medium_factor,
        )

    @property
    def photon_energy_hartree(self) -> float:
        return self.photon_wavenumber_cm_inverse / HARTREE_TO_WAVENUMBER

    @property
    def photon_energy_joule(self) -> float:
        return self.photon_energy_hartree * _HARTREE_TO_JOULE

    def _component_rate(self, strength: float | None, prefactor: float) -> float | None:
        if not strength:
            return strength
        return prefactor * self.photon_energy_hartree**3 * (strength / self.upper_degeneracy)

    @property
    def vacuum_electric_rate_s(self) -> float | None:
        return self._component_rate(self.electric_strength_ea0_squared, _EINSTEIN_A_FACTOR)

    @property
    def vacuum_magnetic_rate_s(self) -> float | None:
        return self._component_rate(self.magnetic_strength_mu_b_squared, _MAGNETIC_EINSTEIN_A_FACTOR)

    @property
    def vacuum_rate_s(self) -> float | None:
        """Sum of supplied vacuum contributions, or None for measured lines."""
        if self.measured_rate_s is not None:
            return None
        return (self.vacuum_electric_rate_s or 0.0) + (self.vacuum_magnetic_rate_s or 0.0)

    @property
    def rate_s(self) -> float:
        """Measured rate or the sum of supplied medium-adjusted rates."""
        if self.measured_rate_s is not None:
            return self.measured_rate_s
        return ((self.vacuum_electric_rate_s or 0.0) * self.electric_medium_factor
                + (self.vacuum_magnetic_rate_s or 0.0) * self.magnetic_medium_factor)
