"""One-electron observables between supplied PySCF active-space roots."""

from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._harmonic_golden_rule import _integer
from .harmonic import _amplitude_array, _real_array


_ORTHONORMAL_ATOL = 1e-8


def _determinant_sector(nelecas: tuple[int, int], ncas: int, label: str) -> tuple[int, int]:
    try:
        nalpha, nbeta = nelecas
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must specify the explicit (nalpha, nbeta) sector") from exc
    sector = (_integer(nalpha, "nalpha"), _integer(nbeta, "nbeta"))
    if max(sector) > ncas:
        raise ValueError("active electron counts cannot exceed ncas for either spin")
    return sector


def _ci_root(vector: ArrayLike, ncas: int, sector: tuple[int, int], label: str) -> NDArray:
    shape = (comb(ncas, sector[0]), comb(ncas, sector[1]))
    root = _amplitude_array(vector, label)
    if root.shape != shape and root.shape != (shape[0] * shape[1],):
        raise ValueError(f"{label} must use the PySCF determinant layout {shape} or its flattened vector")
    root = root.reshape(shape)
    if not np.isclose(np.linalg.norm(root), 1., rtol=0., atol=_ORTHONORMAL_ATOL):
        raise ValueError(f"{label} must be normalized")
    return root


def _root_overlap(bra: NDArray, ket: NDArray) -> float | complex:
    overlap = np.vdot(bra, ket)
    if _ORTHONORMAL_ATOL < abs(overlap) < 1. - _ORTHONORMAL_ATOL:
        raise ValueError("distinct CI roots must be orthogonal in the common determinant basis")
    return overlap


def _transition_density(bra, ket, ncas, sector, *, spin_resolved=False):
    from pyscf.fci import direct_spin1

    kernel = direct_spin1.trans_rdm1s if spin_resolved else direct_spin1.trans_rdm1

    # PySCF's native transition-density kernel takes real-double CI arrays.
    density = np.asarray(kernel(bra.real, ket.real, ncas, sector))
    if np.iscomplexobj(ket):
        density = density + 1j * np.asarray(kernel(bra.real, ket.imag, ncas, sector))
    if np.iscomplexobj(bra):
        density = density - 1j * np.asarray(kernel(bra.imag, ket.real, ncas, sector))
        if np.iscomplexobj(ket):
            density += np.asarray(kernel(bra.imag, ket.imag, ncas, sector))
    return density


def _annihilated_roots(root, ncas, sector, spin):
    from pyscf.fci import addons

    annihilate = (addons.des_a, addons.des_b)[spin]
    vectors = np.stack([annihilate(root.real, ncas, sector, orbital).ravel() for orbital in range(ncas)])
    if np.iscomplexobj(root):
        imag = np.stack([annihilate(root.imag, ncas, sector, orbital).ravel() for orbital in range(ncas)])
        vectors = vectors + 1j * imag
    return vectors


def _prepared_orbitals(mo_coeff, ncore, ncas, ao_overlap):
    orbitals = _real_array(mo_coeff, "mo_coeff")
    if orbitals.ndim != 2 or not ncore + ncas <= orbitals.shape[1] <= orbitals.shape[0]:
        raise ValueError("mo_coeff must contain the requested core and active columns")
    nao = orbitals.shape[0]
    if ao_overlap is not None:
        metric = _real_array(ao_overlap, "ao_overlap")
        if metric.shape != (nao, nao) or not np.allclose(metric, metric.T, rtol=0., atol=_ORTHONORMAL_ATOL):
            raise ValueError("ao_overlap must be a symmetric AO overlap matrix")
        used = orbitals[:, :ncore + ncas]
        if not np.allclose(used.T @ metric @ used, np.eye(used.shape[1]), rtol=0., atol=_ORTHONORMAL_ATOL):
            raise ValueError("core and active orbitals must be orthonormal in the AO overlap metric")
    return orbitals[:, :ncore], orbitals[:, ncore:ncore + ncas]


def _result_value(result):
    if not np.all(np.isfinite(result)):
        raise ValueError("the matrix element exceeds the numerical range")
    return result.item() if result.ndim == 0 else result


def cas_one_electron_matrix_element(
    ao_operator: ArrayLike,
    mo_coeff: ArrayLike,
    ncore: int,
    ncas: int,
    nelecas: tuple[int, int],
    ci_bra: ArrayLike,
    ci_ket: ArrayLike,
    *,
    ao_overlap: ArrayLike | None = None,
) -> float | complex | NDArray:
    """Return <ci_bra|O|ci_ket> in the units of the supplied AO operator.

    Each component of the real or complex operator has shape (nao, nao),
    with row and column denoting the AO bra and ket. The function returns one
    value per leading component. The same operator acts on alpha and beta
    electrons. Use cas_spin_one_electron_matrix_element for spin-dependent
    or spin-changing one-electron operators.

    Both roots use the same real, AO-metric orthonormal MO basis in PySCF
    order (doubly occupied core, active, then virtual). Supply the explicit
    (nalpha, nbeta) determinant sector. Distinct roots are orthogonal and
    diagonal matrix elements can reuse a root. Pass ao_overlap to check the
    metric orthonormality of the occupied-core and active orbitals.
    """
    ncore = _integer(ncore, "ncore")
    ncas = _integer(ncas, "ncas", 1)
    sector = _determinant_sector(nelecas, ncas, "nelecas")
    bra = _ci_root(ci_bra, ncas, sector, "ci_bra")
    ket = _ci_root(ci_ket, ncas, sector, "ci_ket")
    overlap = _root_overlap(bra, ket)

    core, active = _prepared_orbitals(mo_coeff, ncore, ncas, ao_overlap)
    nao = active.shape[0]
    operator = _amplitude_array(ao_operator, "ao_operator")
    if operator.ndim < 2 or operator.shape[-2:] != (nao, nao):
        raise ValueError("ao_operator must have trailing shape (nao, nao)")

    transition = _transition_density(bra, ket, ncas, sector)
    active_operator = active.T @ (operator @ active)
    # PySCF stores T[p,q] = <bra|a†_q a_p|ket> after summing spins.
    result = np.einsum("...pq,qp->...", active_operator, transition)
    if ncore:
        diagonal = np.einsum("pi,...pi->...", core, operator @ core)
        result += 2 * overlap * diagonal
    return _result_value(result)


def cas_spin_one_electron_matrix_element(
    ao_operator: ArrayLike,
    mo_coeff: ArrayLike,
    ncore: int,
    ncas: int,
    nelecas_bra: tuple[int, int],
    nelecas_ket: tuple[int, int],
    ci_bra: ArrayLike,
    ci_ket: ArrayLike,
    *,
    ao_overlap: ArrayLike | None = None,
) -> float | complex | NDArray:
    """Contract supplied spin-resolved AO one-electron integrals between CI roots.

    Operator axes are (..., bra spin, ket spin, AO bra, AO ket), with alpha
    before beta. Each leading component returns a matrix element in the
    units of the operator. Supply independently prepared one-body SOC or
    magnetic-dipole integrals in this convention. Two-body SOC requires a
    separate operator and contraction.

    Both roots use the same real orthonormal orbitals as in the spin-free
    helper. Each root has its own explicit (nalpha, nbeta) active sector.
    A one-body operator connects matching sectors or a single spin flip.
    The common frozen core is factored before the active strings. The
    active determinant uses the PySCF phase convention, with alpha before
    beta and descending orbital index within each group. Core contributions
    are spin diagonal and proportional to CI overlap in a matching sector.
    """
    ncore = _integer(ncore, "ncore")
    ncas = _integer(ncas, "ncas", 1)
    bra_sector = _determinant_sector(nelecas_bra, ncas, "nelecas_bra")
    ket_sector = _determinant_sector(nelecas_ket, ncas, "nelecas_ket")
    bra = _ci_root(ci_bra, ncas, bra_sector, "ci_bra")
    ket = _ci_root(ci_ket, ncas, ket_sector, "ci_ket")
    core, active = _prepared_orbitals(mo_coeff, ncore, ncas, ao_overlap)
    nao = active.shape[0]
    operator = _amplitude_array(ao_operator, "ao_operator")
    if operator.ndim < 4 or operator.shape[-4:] != (2, 2, nao, nao):
        raise ValueError("ao_operator must have trailing shape (2, 2, nao, nao)")

    if bra_sector == ket_sector:
        overlap = _root_overlap(bra, ket)
        spin_diagonal = np.moveaxis(np.diagonal(operator, axis1=-4, axis2=-3), -1, -3)
        transition = _transition_density(bra, ket, ncas, bra_sector, spin_resolved=True)
        active_operator = active.T @ (spin_diagonal @ active)
        result = np.einsum("...spq,sqp->...", active_operator, transition)
        if ncore:
            diagonal = np.einsum("pi,...spi->...", core, spin_diagonal @ core)
            result += overlap * diagonal
    elif sum(bra_sector) == sum(ket_sector) and abs(bra_sector[0] - ket_sector[0]) == 1:
        bra_spin = 0 if bra_sector[0] > ket_sector[0] else 1
        ket_spin = 1 - bra_spin
        bra_removed = _annihilated_roots(bra, ncas, bra_sector, bra_spin)
        ket_removed = _annihilated_roots(ket, ncas, ket_sector, ket_spin)
        transition = bra_removed.conj() @ ket_removed.T
        active_operator = active.T @ (operator[..., bra_spin, ket_spin, :, :] @ active)
        result = np.einsum("...pq,pq->...", active_operator, transition)
    else:
        result = np.zeros(operator.shape[:-4], dtype=np.result_type(operator, bra, ket))
    return _result_value(result)
