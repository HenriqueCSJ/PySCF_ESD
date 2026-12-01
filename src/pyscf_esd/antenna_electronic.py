"""State interaction and operator transformation on prepared electronic bases."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .harmonic import _amplitude_array, _real_array


def _hermitian(array: ArrayLike, shape: tuple[int, ...], name: str) -> NDArray[np.complex128]:
    matrix = _amplitude_array(array, name).astype(np.complex128, copy=False)
    if matrix.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    adjoint = matrix.swapaxes(0, 1).conj()
    scale = np.maximum(abs(matrix.real), abs(matrix.imag)).max(axis=(0, 1))
    if not np.allclose(matrix, adjoint, atol=1e-12 * scale, rtol=0):
        raise ValueError(f"{name} must be Hermitian in its two electronic state indices")
    return 0.5 * matrix + 0.5 * adjoint


@dataclass(frozen=True)
class SOCStateInteraction:
    """SOC eigenstates with energies in eV and columns in the input component basis.

    Eigenvector phases are arbitrary and remain complex. Within an exactly
    degenerate eigenspace the individual columns can mix under a unitary
    rotation. Sum over that eigenspace to obtain a basis-invariant projector
    weight. Assign state or multiplet labels using independently known character.
    """

    energies_ev: NDArray[np.float64]
    eigenvectors: NDArray[np.complex128]

    def __post_init__(self):
        energies = _real_array(self.energies_ev, "mixed energies in eV").copy()
        vectors = _amplitude_array(self.eigenvectors, "SOC eigenvectors").astype(np.complex128)
        n = energies.size
        if energies.ndim != 1 or not n or vectors.shape != (n, n):
            raise ValueError("supply one energy per component and a square matrix of SOC eigenvectors")
        if not np.allclose(vectors.conj().T @ vectors, np.eye(n), atol=1e-10, rtol=0):
            raise ValueError("SOC eigenvectors must be orthonormal in the supplied component basis")
        energies.setflags(write=False)
        vectors.setflags(write=False)
        object.__setattr__(self, "energies_ev", energies)
        object.__setattr__(self, "eigenvectors", vectors)

    @property
    def basis_character(self) -> NDArray[np.float64]:
        """Squared component weights indexed by original component, then mixed state."""
        return np.abs(self.eigenvectors) ** 2

    def projector_weights(self, basis_indices: Iterable[int]) -> NDArray[np.float64]:
        """Project each mixed state onto an explicitly selected input-component group."""
        indices = tuple(basis_indices)
        if (not indices or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral)
                               or not 0 <= i < self.energies_ev.size for i in indices)
                or len(indices) != len(set(indices))):
            raise ValueError("projector indices must be distinct zero-based input components")
        return np.sum(abs(self.eigenvectors[list(indices), :]) ** 2, axis=0)

    def transform_cartesian(self, operator: ArrayLike) -> NDArray[np.complex128]:
        """Transform Hermitian Cartesian ED or MD operators in input order x, y, z.

        The input and output axes are final state, initial state, Cartesian
        component. Operator units and complex amplitudes are preserved.
        """
        n = self.energies_ev.size
        matrix = _hermitian(operator, (n, n, 3), "Cartesian operator")
        return transform_coupling(matrix, final=self, initial=self)


def diagonalize_soc(spin_component_energies_ev: ArrayLike, soc_ev: ArrayLike) -> SOCStateInteraction:
    """Diagonalize diag(spin_component_energies_ev) + soc_ev on its supplied energy zero.

    Supply the same complete orthonormal basis of spin components and order
    for both inputs. Include SOC diagonal corrections in soc_ev if available.
    The output column order follows the eigenenergies.
    """
    energies = _real_array(spin_component_energies_ev, "spin-component energies in eV")
    if energies.ndim != 1 or not energies.size:
        raise ValueError("provide a nonempty one-dimensional sequence of spin-component energies")
    n = energies.size
    hamiltonian = _hermitian(soc_ev, (n, n), "SOC matrix in eV")
    # Remove the common reference before adding SOC to the diagonal.
    reference = 0.5 * energies.min() + 0.5 * energies.max()
    with np.errstate(over="ignore", invalid="ignore"):
        hamiltonian[np.diag_indices(n)] += energies - reference
    if not np.isfinite(hamiltonian).all():
        raise ValueError("spin-component Hamiltonian exceeds the numerical range")
    eigenenergies, vectors = np.linalg.eigh(hamiltonian)
    return SOCStateInteraction(eigenenergies + reference, vectors)


def transform_coupling(
    coupling: ArrayLike,
    *,
    final: SOCStateInteraction,
    initial: SOCStateInteraction,
) -> NDArray[np.complex128]:
    """Apply U_final† V U_initial to a rectangular coupling amplitude block.

    The original block's leading axes are final and initial spin components.
    Additional axes are preserved. The basis change acts coherently before
    any squared magnitude, and the output keeps the supplied operator units.
    """
    block = _amplitude_array(coupling, "coupling block")
    expected = (final.energies_ev.size, initial.energies_ev.size)
    if block.ndim < 2 or block.shape[:2] != expected:
        raise ValueError(f"coupling block must have leading shape {expected} in final, initial order")
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = np.einsum("ai,ab...,bj->ij...", final.eigenvectors.conj(), block,
                                initial.eigenvectors, optimize=True)
    if not np.isfinite(transformed).all():
        raise ValueError("mixed coupling amplitudes exceed the numerical range")
    return transformed
