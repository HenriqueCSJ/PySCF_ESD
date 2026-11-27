"""State labels, geometries and phases for electronic coupling data."""

from dataclasses import dataclass
import re

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._harmonic_golden_rule import _shape


def _canonical_state_label(label):
    """Return the spin and rank of a conventional S0, S1 or T1-style label."""
    if not isinstance(label, str):
        return None
    match = re.fullmatch(r"([ST])(\d+)", label.strip(), flags=re.IGNORECASE)
    return (match[1].upper(), int(match[2])) if match else None


@dataclass(frozen=True)
class _CouplingFrame:
    atoms: tuple[str, ...]
    charge: int
    coordinates_bohr: NDArray[np.float64]

    @classmethod
    def from_mol(cls, mol):
        atoms = tuple(mol.atom_pure_symbol(i) for i in range(mol.natm))
        return cls(atoms, mol.charge, _shape(mol.atom_coords(), (mol.natm, 3), "coupling geometry in bohr"))

    def require_match(self, mol):
        other = self.from_mol(mol)
        if self.atoms != other.atoms or self.charge != other.charge or not np.allclose(
            self.coordinates_bohr, other.coordinates_bohr, atol=1e-8, rtol=0,
        ):
            raise ValueError("the electronic coupling must use the same ordered atoms, charge, geometry, and Cartesian frame")


@dataclass(frozen=True)
class CouplingSlopes:
    """Phase-matched central differences and the observed change under step halving."""

    derivatives: NDArray
    step_halving_change: NDArray[np.float64]


def phase_matched_coupling_slopes(
    coarse_samples: ArrayLike,
    fine_samples: ArrayLike,
    *,
    coarse_step: float,
    coarse_state_overlaps: ArrayLike,
    fine_state_overlaps: ArrayLike,
    minimum_overlap: float = 0.9,
    atol: float = 1e-8,
    rtol: float = 0.01,
) -> CouplingSlopes:
    """Differentiate already tracked real-state NAC or complex SOC samples.

    Supply coupling arrays shaped ``(direction, 2, ...)`` at displacements
    ``(-h, +h)`` and ``(-h/2, +h/2)`` in a common coordinate and spin frame.
    The overlap arrays have shape ``(direction, 2, 2)``. Their last axis
    contains the signed overlaps of each sample's real final and initial
    states with their independently tracked reference states, in that order.
    The helper aligns each sample to those phases before step-halving checks.
    The caller establishes root identity and the displacements. Derivative
    units are the input coupling units divided by the displacement unit.
    """
    width = float(_shape(coarse_step, (), "coarse_step"))
    minimum_overlap = float(_shape(minimum_overlap, (), "minimum_overlap"))
    atol = float(_shape(atol, (), "atol"))
    rtol = float(_shape(rtol, (), "rtol"))
    if not (width > 0 and 0.5 < minimum_overlap <= 1 and atol >= 0 and rtol >= 0):
        raise ValueError("require positive step, overlap threshold in (0.5, 1], and nonnegative tolerances")
    coarse_shape = np.shape(coarse_samples)
    if len(coarse_shape) < 2 or not coarse_shape[0] or coarse_shape[1] != 2:
        raise ValueError("coupling samples must have shape (direction, 2, ...) at negative and positive steps")

    def differentiate(samples, overlaps, denominator):
        samples = _shape(samples, coarse_shape, "coupling samples", complex_allowed=True)
        overlaps = _shape(overlaps, (*coarse_shape[:2], 2), "signed reference state overlaps")
        if np.any(np.abs(overlaps) < minimum_overlap) or np.any(np.abs(overlaps) > 1 + 1e-8):
            raise ValueError("each displaced state needs a qualified signed overlap with its normalized reference")
        signs = np.prod(np.sign(overlaps), axis=-1)
        phased = samples * signs.reshape(*signs.shape, *((1,) * (samples.ndim - 2)))
        return (phased[:, 1] - phased[:, 0]) / denominator

    coarse = differentiate(coarse_samples, coarse_state_overlaps, 2 * width)
    fine = differentiate(fine_samples, fine_state_overlaps, width)
    error = np.abs(fine - coarse)
    if not np.isfinite(error).all() or np.any(error > atol + rtol * np.abs(fine)):
        raise ValueError("coupling derivatives fail the step-halving tolerance")
    fine.setflags(write=False)
    error.setflags(write=False)
    return CouplingSlopes(fine, error)
