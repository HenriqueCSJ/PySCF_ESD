"""Golden-rule rates for prepared harmonic singlet–triplet channels."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._harmonic_golden_rule import (
    _TERMS, HarmonicBroadening, HarmonicPreparation, _LinearOperator, _labels, _probabilities, _run_rate, _shape,
)
from .coupling_samples import _canonical_state_label
from .harmonic import _real_array
from .spectral_properties import HARTREE_TO_WAVENUMBER

if TYPE_CHECKING:
    from pyscf.gto import Mole

    from .pyscf_soc import GroundTripletSOC


def _validate_spin_labels(initial_state, final_state, spin_preparation):
    spins = ("T", "S") if spin_preparation == "initial_triplet" else ("S", "T")
    for name, label, spin in zip(("initial", "final"), (initial_state, final_state), spins):
        state = _canonical_state_label(label)
        if state is not None and (state[0] != spin or state == ("T", 0)):
            raise ValueError(f"canonical {name} state label {label!r} conflicts with the ISC spin preparation")


@dataclass(frozen=True)
class ISCChannel:
    """A state pair with Q_f = J Q_i + K and a complex affine SOC operator.

    Frequencies and SOC are in Hartree. Coordinates use sqrt(electron mass)
    * bohr, and the slope rows use the signed modes of ``expansion_origin``.
    The electronic gap is final minus initial at their respective minima.
    The spin labels name the common basis of the SOC vector and slopes.
    With ``spin_preparation="initial_triplet"``, the three components are
    averaged using the supplied incoherent initial populations. With
    ``spin_preparation="final_triplet"``, the three accepting components
    are summed.
    """

    initial_frequencies_hartree: ArrayLike
    final_frequencies_hartree: ArrayLike
    electronic_gap_hartree: float = field(kw_only=True)
    soc_hartree: ArrayLike = field(kw_only=True)
    soc_derivatives: ArrayLike | None = None
    rotation: ArrayLike | None = None
    shift_au: ArrayLike | None = None
    expansion_origin: Literal["initial", "final"] = "initial"
    initial_state: str = "S1"
    final_state: str = "T1"
    initial_character: str | None = None
    final_character: str | None = None
    spin_basis: tuple[str, ...] = ("x", "y", "z")
    spin_weights: ArrayLike | None = None
    initial_mode_labels: tuple[str, ...] | None = None
    final_mode_labels: tuple[str, ...] | None = None
    energy_reference: str | None = None
    source: str | None = None
    spin_preparation: Literal["final_triplet", "initial_triplet"] | None = None

    def __post_init__(self):
        initial = _real_array(self.initial_frequencies_hartree, "initial frequencies")
        if initial.ndim != 1:
            raise ValueError("initial frequencies must be a vector")
        n = initial.size
        final = _shape(self.final_frequencies_hartree, (n,), "final frequencies")
        if np.any(initial <= 0) or np.any(final <= 0):
            raise ValueError("harmonic frequencies must be strictly positive")
        if self.expansion_origin not in ("initial", "final"):
            raise ValueError("expansion_origin must be initial or final")
        for name in ("initial_state", "final_state", "initial_character", "final_character", "energy_reference", "source"):
            value = getattr(self, name)
            if value is None and name not in ("initial_state", "final_state"):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        spin_basis = _labels(self.spin_basis, len(self.spin_basis), "spin_basis")
        if not spin_basis:
            raise ValueError("spin_basis must name at least one component")
        spin_weights = self.spin_weights
        if spin_weights is not None:
            spin_weights = _probabilities(spin_weights, len(spin_basis), "spin_weights")
        if self.spin_preparation not in (None, "final_triplet", "initial_triplet"):
            raise ValueError("spin_preparation must be final_triplet or initial_triplet")
        if self.spin_preparation is not None:
            if len(spin_basis) != 3:
                raise ValueError("explicit triplet preparation requires all three spin components")
            if (spin_weights is not None) != (self.spin_preparation == "initial_triplet"):
                raise ValueError("spin_weights are required for an initial triplet and absent for a final triplet")
            _validate_spin_labels(self.initial_state, self.final_state, self.spin_preparation)
        rotation = _shape(np.eye(n) if self.rotation is None else self.rotation, (n, n), "rotation")
        if not np.allclose(rotation.T @ rotation, np.eye(n), atol=1e-8, rtol=0):
            raise ValueError("rotation must be an orthogonal square Duschinsky matrix")
        values = {
            "initial_frequencies_hartree": _shape(initial, (n,), "initial frequencies"),
            "final_frequencies_hartree": final,
            "electronic_gap_hartree": float(_shape(self.electronic_gap_hartree, (), "electronic gap")),
            "soc_hartree": _shape(self.soc_hartree, (len(spin_basis),), "soc_hartree", complex_allowed=True),
            "rotation": rotation,
            "shift_au": _shape(np.zeros(n) if self.shift_au is None else self.shift_au, (n,), "shift_au"),
            "spin_basis": spin_basis,
            "spin_weights": spin_weights,
        }
        if self.soc_derivatives is not None:
            values["soc_derivatives"] = _shape(
                self.soc_derivatives, (n, len(spin_basis)), "soc_derivatives", complex_allowed=True,
            )
        for name in ("initial_mode_labels", "final_mode_labels"):
            labels = getattr(self, name)
            values[name] = _labels(
                tuple(str(mode + 1) for mode in range(n)) if labels is None else labels, n, name,
            )
        for name, value in values.items():
            object.__setattr__(self, name, value)
        if not isfinite(self.gap_00_hartree):
            raise ValueError("0–0 gap exceeds the numerical range")

    @property
    def zero_point_correction_hartree(self) -> float:
        return float(0.5 * np.sum(self.final_frequencies_hartree - self.initial_frequencies_hartree))

    @property
    def gap_00_hartree(self) -> float:
        return self.electronic_gap_hartree + self.zero_point_correction_hartree

    def _operator(self):
        """Return Condon and promoting amplitudes in the initial coordinates."""
        c = self.soc_hartree.astype(complex)
        slope = self.soc_derivatives
        if slope is None:
            slope = np.zeros((self.initial_frequencies_hartree.size, c.size), dtype=complex)
        offset = np.zeros_like(c)
        if self.expansion_origin == "final":
            # Keep this offset in the linear term of the requested expansion.
            offset = self.shift_au @ slope
            slope = self.rotation.T @ slope
        ladder = slope / np.sqrt(2 * self.initial_frequencies_hartree[:, None])
        return _LinearOperator(c, offset, ladder, lowering_sign=1)


def prepare_isc_channel(
    initial_mol: Mole,
    final_mol: Mole,
    initial_hessian: ArrayLike,
    final_hessian: ArrayLike,
    *,
    initial_energy_hartree: float,
    final_energy_hartree: float,
    initial_gradient: ArrayLike,
    final_gradient: ArrayLike,
    soc_hartree: ArrayLike,
    soc_derivatives: ArrayLike | None = None,
    soc_cartesian_derivatives_hartree_per_bohr: ArrayLike | None = None,
    expansion_origin: Literal["initial", "final"] = "initial",
    masses_amu: ArrayLike | None = None,
    stationary_tolerance: float = 1e-5,
    subspace_tolerance: float = 1e-3,
    **channel_labels,
) -> ISCChannel:
    """Prepare an ISC channel from two completed PySCF stationary surfaces.

    Supply separately tracked initial and final states in matching ordered
    atom/isotope correspondence and with a common total electronic energy
    reference. Each geometry, gradient (Hartree/bohr) and Hessian
    (Hartree/bohr²) is interpreted in its own Mole's native Cartesian frame.

    Provide normal derivatives in the selected surface's signed mode order,
    or Cartesian derivatives with shape (natm, 3, n_spin) taken in the local
    geometry's native frame. The SOC and derivatives share a spin basis and
    electronic phase. Nuclear alignment acts on the derivative coordinate
    axis. The supplied spin labels continue to describe the original basis.
    """
    from .pyscf_adapter import _adiabatic_hessian_parameters

    if expansion_origin not in ("initial", "final"):
        raise ValueError("expansion_origin must be initial or final")
    if soc_derivatives is not None and soc_cartesian_derivatives_hartree_per_bohr is not None:
        raise ValueError("choose either normal or Cartesian SOC derivatives")
    geometry = _adiabatic_hessian_parameters(
        initial_mol, final_mol, initial_hessian, final_hessian,
        ground_energy_hartree=initial_energy_hartree, excited_energy_hartree=final_energy_hartree,
        ground_gradient=initial_gradient, excited_gradient=final_gradient, masses_amu=masses_amu,
        stationary_tolerance=stationary_tolerance, subspace_tolerance=subspace_tolerance,
        surface_labels=("initial", "final"),
    )
    if soc_cartesian_derivatives_hartree_per_bohr is not None:
        cartesian = _shape(soc_cartesian_derivatives_hartree_per_bohr, (initial_mol.natm, 3, np.size(soc_hartree)),
                           "Cartesian SOC derivatives", complex_allowed=True)
        if expansion_origin == "initial":
            modes = geometry.ground_cartesian_mode_derivatives_au
        else:
            # Convert the aligned displacement vectors to the native frame
            # of the supplied final-surface Cartesian derivatives.
            modes = geometry.excited_cartesian_mode_derivatives_au @ geometry.excited_alignment_rotation.T
        soc_derivatives = np.einsum("kax,axs->ks", modes, cartesian)
    return ISCChannel(
        geometry.ground_frequencies_hartree, geometry.excited_frequencies_hartree,
        electronic_gap_hartree=float(final_energy_hartree) - float(initial_energy_hartree),
        soc_hartree=soc_hartree, soc_derivatives=soc_derivatives, rotation=geometry.rotation, shift_au=geometry.shift_au,
        expansion_origin=expansion_origin, **channel_labels,
    )


def prepare_reverse_isc_channel(
    initial_mol: Mole, final_mol: Mole, initial_hessian: ArrayLike, final_hessian: ArrayLike,
    *, coupling: GroundTripletSOC, spin_weights: ArrayLike,
    expansion_origin: Literal["initial", "final"] = "initial",
    soc_cartesian_derivatives_hartree_per_bohr: ArrayLike | None = None,
    **surface_data,
) -> ISCChannel:
    """Prepare a triplet-to-ground-singlet Golden Rule channel from native SOC.

    Weights are the incoherent initial triplet populations in Cartesian
    x, y, z order and must sum to one. Optional externally supplied Cartesian
    slopes are <S0|H_SO|T_i> derivatives in the same phases and fixed spin
    frame as ``coupling``. For finite differences, align the phases with
    ``phase_matched_coupling_slopes`` before passing Cartesian slope rows.
    The SOC geometry must match the named expansion surface in its own
    Cartesian frame. Supply the emitting triplet and absorbing ground
    singlet stationary surfaces to the adapter in that order. Conventional
    state labels specify an excited triplet and S0. Descriptive labels are
    also accepted for the same states.
    """
    from .pyscf_soc import GroundTripletSOC

    if not isinstance(coupling, GroundTripletSOC):
        raise TypeError("coupling must be a GroundTripletSOC")
    if expansion_origin not in ("initial", "final"):
        raise ValueError("expansion_origin must be initial or final")
    if coupling._frame is None:
        raise ValueError("the selected SOC needs its native geometry and Cartesian frame")
    coupling._frame.require_match(initial_mol if expansion_origin == "initial" else final_mol)
    native_slopes = coupling.cartesian_derivatives_hartree_per_bohr
    if native_slopes is not None and soc_cartesian_derivatives_hartree_per_bohr is not None:
        raise ValueError("choose the native analytic SOC slopes or supplied Cartesian slopes")
    if "soc_derivatives" in surface_data:
        raise ValueError("supply Cartesian SOC slopes in the same frame as the electronic coupling")
    surface_data.setdefault("initial_state", f"T{coupling.triplet_root + 1}")
    surface_data.setdefault("final_state", "S0")
    _validate_spin_labels(surface_data["initial_state"], surface_data["final_state"], "initial_triplet")
    final = _canonical_state_label(surface_data["final_state"])
    if final is not None and final != ("S", 0):
        raise ValueError("the native ground–triplet SOC requires the canonical final state S0")
    surface_data.setdefault("source", "CPU PySCF restricted TDA Breit–Pauli SOMF ground–triplet SOC")
    return prepare_isc_channel(
        initial_mol, final_mol, initial_hessian, final_hessian,
        soc_hartree=coupling.soc_hartree, spin_basis=coupling.spin_basis, spin_weights=spin_weights,
        spin_preparation="initial_triplet", expansion_origin=expansion_origin,
        soc_cartesian_derivatives_hartree_per_bohr=(
            native_slopes if native_slopes is not None else soc_cartesian_derivatives_hartree_per_bohr
        ), **surface_data,
    )


@dataclass(frozen=True)
class ISCPreparation(HarmonicPreparation):
    """A Boltzmann distribution or an incoherent mixture of specified levels."""


@dataclass(frozen=True)
class ISCBroadening(HarmonicBroadening):
    """Normalized mismatch kernel with Gaussian σ or Lorentzian HWHM in cm⁻¹."""


@dataclass(frozen=True)
class ISCResult:
    """Resolved golden-rule rates in s⁻¹ and resonance convergence diagnostics."""

    channel: ISCChannel
    preparation: ISCPreparation
    broadening: ISCBroadening
    method: str
    constant_rate_s_inverse: NDArray[np.float64]
    linear_rate_s_inverse: NDArray[np.float64]
    interference_rate_s_inverse: NDArray[np.float64]
    rate_s_inverse: NDArray[np.float64]
    converged: bool
    diagnostics: dict

    @property
    def invariant_rate_s_inverse(self) -> float:
        """Sum the resolved rates in the shared degenerate spin basis."""
        return float(self.rate_s_inverse.sum())

    @property
    def total_rate_s_inverse(self) -> float:
        weights = self.channel.spin_weights
        return self.invariant_rate_s_inverse if weights is None else float(weights @ self.rate_s_inverse)

    def to_dict(self):
        channel = self.channel
        terms = (self.constant_rate_s_inverse, self.linear_rate_s_inverse, self.interference_rate_s_inverse,
                 self.rate_s_inverse)
        weights = channel.spin_weights
        return {
            "initial_state": channel.initial_state,
            "final_state": channel.final_state,
            "initial_character": channel.initial_character,
            "final_character": channel.final_character,
            "energy_reference": channel.energy_reference,
            "source": channel.source,
            "gap_convention": "final minus initial",
            "electronic_gap_hartree": channel.electronic_gap_hartree,
            "zero_point_correction_hartree": channel.zero_point_correction_hartree,
            "gap_00_hartree": channel.gap_00_hartree,
            "gap_00_cm_inverse": channel.gap_00_hartree * HARTREE_TO_WAVENUMBER,
            "expansion_origin": channel.expansion_origin,
            "coordinate_units": "sqrt(electron mass) * bohr",
            "initial_mode_labels": list(channel.initial_mode_labels),
            "final_mode_labels": list(channel.final_mode_labels),
            "spin_basis": list(channel.spin_basis),
            "spin_weights": None if weights is None else weights.tolist(),
            "spin_preparation": channel.spin_preparation or ("final_triplet" if weights is None else "initial_triplet"),
            "preparation": self.preparation.to_dict(),
            "broadening": self.broadening.to_dict(),
            "method": self.method,
            "rates_s_inverse": {name: value.tolist() for name, value in zip(_TERMS, terms)},
            "spin_summed_rates_s_inverse": {name: float(value.sum()) for name, value in zip(_TERMS, terms)},
            "total_rates_s_inverse": {name: float(value.sum() if weights is None else weights @ value)
                                      for name, value in zip(_TERMS, terms)},
            "converged": self.converged,
            "diagnostics": self.diagnostics,
        }


def run_prepared_isc(
    channel: ISCChannel,
    *,
    preparation: ISCPreparation = ISCPreparation(),
    broadening: ISCBroadening,
    method: Literal["correlation", "explicit"] = "correlation",
    initial_max_quanta: int = 0,
    final_max_quanta: int = 5,
    max_overlaps: int = 250_000,
    time_step_inverse_cm: float | None = None,
    time_window_inverse_cm: float | None = None,
    max_time_points: int = 100_001,
    max_projection_states: int = 4096,
    convergence_rtol: float = 0.005,
    convergence_atol_s_inverse: float = 0.0,
) -> ISCResult:
    """Evaluate the signed mismatch kernel at zero and apply the rate prefactor.

    The correlation path sums all final levels and checks step halving, window
    doubling and an incommensurate grid at the given linewidth. Time controls
    refer to the coarse grid. The explicit path uses total occupation cutoffs
    and tests a missing strength bound against the normalized kernel peak.
    """
    if not isinstance(channel, ISCChannel) or not isinstance(preparation, ISCPreparation) or not isinstance(broadening, ISCBroadening):
        raise TypeError("expected ISCChannel, ISCPreparation and ISCBroadening")
    rate, converged, diagnostics = _run_rate(
        channel, preparation, broadening, channel._operator(), method=method,
        initial_max_quanta=initial_max_quanta, final_max_quanta=final_max_quanta, max_overlaps=max_overlaps,
        time_step_inverse_cm=time_step_inverse_cm, time_window_inverse_cm=time_window_inverse_cm,
        max_time_points=max_time_points, max_projection_states=max_projection_states,
        convergence_rtol=convergence_rtol, convergence_atol_s_inverse=convergence_atol_s_inverse,
        component_weights=channel.spin_weights,
    )
    return ISCResult(channel, preparation, broadening, method, *rate, converged, diagnostics)


_ARCHIVE_ARRAYS = ("initial_frequencies_hartree", "final_frequencies_hartree", "soc_hartree", "soc_derivatives",
                   "rotation", "shift_au", "spin_weights")
_ARCHIVE_METADATA = ("electronic_gap_hartree", "expansion_origin", "initial_state", "final_state", "initial_character",
                     "final_character", "spin_basis", "initial_mode_labels", "final_mode_labels", "energy_reference", "source")
_ARCHIVE_FORMAT = "pyscf_esd.isc_channel"
_OPTIONAL_ARRAYS = {"soc_derivatives", "spin_weights"}


def save_isc_channel(path, channel: ISCChannel):
    """Atomically write a prepared channel, preserving the signed complex SOC."""
    from ._npz_io import _atomic_savez

    if not isinstance(channel, ISCChannel):
        raise TypeError("channel must be an ISCChannel")
    metadata = {name: getattr(channel, name) for name in _ARCHIVE_METADATA}
    arrays = {name: getattr(channel, name) for name in _ARCHIVE_ARRAYS if getattr(channel, name) is not None}
    version = 1 if channel.spin_preparation is None else 2
    if version == 2:
        metadata["spin_preparation"] = channel.spin_preparation
    metadata.update(format=_ARCHIVE_FORMAT, schema_version=version, optional_arrays=sorted(_OPTIONAL_ARRAYS & arrays.keys()))
    _atomic_savez(path, metadata=np.array(json.dumps(metadata, allow_nan=False)), **arrays)


def load_isc_channel(path) -> ISCChannel:
    """Load a prepared ISC channel without unpickling data or running PySCF."""
    from zipfile import BadZipFile

    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if not isinstance(metadata, dict) or metadata.pop("format", None) != _ARCHIVE_FORMAT:
                raise ValueError("expected a prepared ISC channel archive")
            version = metadata.pop("schema_version", None)
            if type(version) is not int or version not in (1, 2):
                raise ValueError("unsupported ISC channel archive version")
            optional = metadata.pop("optional_arrays", None)
            if not isinstance(optional, list) or not set(optional) <= _OPTIONAL_ARRAYS:
                raise ValueError("invalid optional ISC archive fields")
            expected = (set(_ARCHIVE_ARRAYS) - _OPTIONAL_ARRAYS) | set(optional) | {"metadata"}
            metadata_fields = set(_ARCHIVE_METADATA)
            if version == 2:
                metadata_fields.add("spin_preparation")
                if metadata.get("spin_preparation") not in ("final_triplet", "initial_triplet"):
                    raise ValueError("invalid ISC archive spin preparation")
            if set(metadata) != metadata_fields or set(archive.files) != expected or len(archive.files) != len(expected):
                raise ValueError("invalid ISC channel archive fields")
            arrays = {name: archive[name] for name in _ARCHIVE_ARRAYS if name in archive.files}
            return ISCChannel(**metadata, **arrays)
    except (KeyError, TypeError, EOFError, BadZipFile, AttributeError) as exc:
        raise ValueError("invalid or incomplete ISC channel archive") from exc
