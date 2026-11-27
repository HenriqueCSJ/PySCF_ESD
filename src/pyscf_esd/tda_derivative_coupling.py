"""Same-spin, excited-state derivative couplings in restricted CPU PySCF TDA."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._harmonic_golden_rule import _shape
from .coupling_samples import _CouplingFrame
from .pyscf_soc import _read_roots
from .tda_nuclear_response import analytic_tda_nuclear_response


@dataclass(frozen=True)
class TDAPairDerivativeCoupling:
    """Signed Cartesian derivative of the initial ket against the final bra."""

    final_root: int
    initial_root: int
    singlet: bool
    cartesian_per_bohr: NDArray[np.float64]
    vertical_gap_hartree: float  # Initial minus final, the response denominator.
    root_separations_hartree: tuple[float, float]
    root_residuals_hartree: tuple[float, float]
    orbital_response_residual: float
    orbital_connection_symmetry_error_per_bohr: float
    final_phase: int
    initial_phase: int
    _frame: _CouplingFrame


def _state_phase(phase, name):
    raw = np.asarray(phase)
    if raw.ndim or raw.dtype.kind not in "iuf" or raw.item() not in (-1, 1):
        raise ValueError(f"{name} must be +1 or -1")
    return int(raw.item())


def _positive_tolerance(value, name):
    value = float(_shape(value, (), name))
    if value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _isolated_roots(td, roots, shape, *, singlet, gap_tolerance):
    indices, energies, amplitudes = _read_roots(td, roots, shape, singlet=singlet)
    if getattr(td, "wfnsym", None) is not None:
        raise ValueError("derivative couplings require an unfiltered spatial TDA spectrum")
    spectrum = np.asarray(td.e)
    if (np.iscomplexobj(spectrum) or not np.isfinite(spectrum).all() or np.any(spectrum <= 0)
            or np.any(np.diff(spectrum) < 0) or not np.all(td.converged)):
        raise ValueError("isolation checks require a positive, converged, sorted TDA spectrum")
    if len(spectrum) < np.prod(shape):
        if max(indices) == len(spectrum) - 1:
            raise ValueError("solve a higher TDA root to check target-root isolation")
        if np.any(energies - td.positive_eig_threshold < gap_tolerance):
            raise ValueError("the positive-eigenvalue threshold prevents checking target-root isolation")
    gaps = tuple(float(np.min(np.abs(np.delete(spectrum, root) - energy), initial=np.inf))
                 for root, energy in zip(indices, energies))
    if min(gaps) < gap_tolerance:
        raise ValueError("selected TDA roots must be isolated from all retained neighboring roots")
    flat = amplitudes.reshape(len(amplitudes), -1)
    if not np.allclose(flat @ flat.T, np.eye(len(flat)), atol=1e-8, rtol=0):
        raise ValueError("selected native TDA amplitudes must be mutually orthogonal and normalized")
    amplitudes /= np.linalg.norm(flat, axis=1)[:, None, None]
    return indices, energies, amplitudes, gaps


def _orbital_connection(response):
    """The derivative of <MO(R)|MO(R+dR)> with the bra geometry fixed."""
    mf = response.mf
    coeff = np.asarray(mf.mo_coeff)
    overlap_term = coeff.T @ mf.get_ovlp() @ response.mo_coeff_derivatives
    # int1e_ipovlp differentiates the bra with respect to electron position.
    # Transpose to differentiate the ket and negate for nuclear motion.
    ket_gradient = -mf.mol.intor("int1e_ipovlp", comp=3).swapaxes(-1, -2)
    connection = np.empty_like(overlap_term)
    ao_by_atom = mf.mol.aoslice_by_atom()[:, 2:]
    for i, direction in enumerate(response.directions):
        ket = np.zeros_like(coeff)
        for displacement, (start, stop) in zip(direction, ao_by_atom):
            ket += (displacement @ ket_gradient[:, :, start:stop].reshape(3, -1)).reshape(
                coeff.shape[0], stop - start,
            ) @ coeff[start:stop]
        connection[i] = overlap_term[i] + coeff.T @ ket
    symmetry_error = float(np.max(np.abs(connection + connection.swapaxes(-1, -2))))
    if not np.isfinite(symmetry_error) or symmetry_error > 1e-8:
        raise ValueError("the first-order orbital connection violates the orthonormal moving-frame gauge")
    return (connection - connection.swapaxes(-1, -2)) * 0.5, symmetry_error


def analytic_tda_pair_derivative_coupling(
    td, final_root: int, initial_root: int, *, final_phase: int = 1, initial_phase: int = 1,
    root_gap_tolerance: float = 1e-5, response_tolerance: float = 1e-8,
    cphf_tolerance: float = 1e-10, max_cycle: int = 150, progress=None,
) -> TDAPairDerivativeCoupling:
    """Return <TDA_f|∇_R TDA_i> in inverse bohr for a native real RKS/TDA pair.

    Both zero-based roots belong to the supplied solved spin manifold.
    Use ``td.singlet=True`` for S_n↔S_m and ``False`` for T_n↔T_m, with
    the same triplet spin component on each side. Include a solved root
    above the pair, or the complete spectrum. The independent phase signs
    multiply the stored native roots. The response uses the analytic CPU
    all-electron global LDA/GGA implementation and differentiates the
    spin-adapted singles, including the occupied and virtual orbital
    connection. The native Cartesian frame is used without an ETF correction.
    """
    final_phase = _state_phase(final_phase, "final_phase")
    initial_phase = _state_phase(initial_phase, "initial_phase")
    root_gap_tolerance = _positive_tolerance(root_gap_tolerance, "root_gap_tolerance")
    response_tolerance = _positive_tolerance(response_tolerance, "response_tolerance")
    mf = getattr(td, "_scf", None)
    singlet = getattr(td, "singlet", None)
    if not isinstance(singlet, (bool, np.bool_)):
        raise ValueError("supply a native restricted TDA solver with a specified spin manifold")
    occupations = np.asarray(getattr(mf, "mo_occ", None))
    shape = np.count_nonzero(occupations == 2), np.count_nonzero(occupations == 0)
    indices, energies, amplitudes, separations = _isolated_roots(
        td, (final_root, initial_root), shape, singlet=singlet, gap_tolerance=root_gap_tolerance,
    )
    response = analytic_tda_nuclear_response(mf, cphf_tolerance=cphf_tolerance, max_cycle=max_cycle, progress=progress)
    actions = response.operator_action(amplitudes, singlet=singlet)
    residuals = np.linalg.norm((actions - energies[:, None, None] * amplitudes).reshape(2, -1), axis=1)
    if any(not np.isfinite(residual) or residual > min(response_tolerance, 0.1 * gap)
           for residual, gap in zip(residuals, separations)):
        raise ValueError("the eigenpair residual is too large to qualify the selected TDA roots")

    final, initial = amplitudes * np.array([final_phase, initial_phase])[:, None, None]
    bilinears = response.operator_derivative_bilinears(
        [final, initial], [initial, final], singlet=singlet,
    )
    if not np.allclose(bilinears[:, 0], bilinears[:, 1], atol=response_tolerance, rtol=1e-8):
        raise ValueError("the first-order TDA operator violates the pair symmetry check")
    gap = float(energies[1] - energies[0])
    connection, symmetry_error = _orbital_connection(response)
    occupied = shape[0]
    particle = np.einsum("ia,xab,ib->x", final, connection[:, occupied:, occupied:], initial)
    hole = np.einsum("ia,xji,ja->x", final, connection[:, :occupied, :occupied], initial)
    cartesian = bilinears.mean(axis=1) / gap + particle - hole
    frame = _CouplingFrame.from_mol(mf.mol)
    cartesian = _shape(cartesian.reshape(frame.coordinates_bohr.shape), frame.coordinates_bohr.shape,
                       "Cartesian TDA pair derivative coupling")
    return TDAPairDerivativeCoupling(
        *indices, bool(singlet), cartesian, gap, separations, tuple(map(float, residuals)),
        response.orbital_response_residual, symmetry_error, final_phase, initial_phase, frame,
    )
