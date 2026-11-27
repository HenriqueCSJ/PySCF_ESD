"""Golden Rule internal-conversion rates for prepared harmonic state pairs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Literal
from zipfile import BadZipFile

import numpy as np
from numpy.typing import ArrayLike

from ._harmonic_golden_rule import (
    HarmonicBroadening, HarmonicPreparation, _LinearOperator, _labels, _run_rate, _shape,
)
from .coupling_samples import _canonical_state_label
from .harmonic import _real_array
from .spectral_properties import HARTREE_TO_WAVENUMBER

if TYPE_CHECKING:
    from pyscf.gto import Mole

    from .tda_derivative_coupling import TDAPairDerivativeCoupling


@dataclass(frozen=True)
class ICPreparation(HarmonicPreparation):
    """An initial Boltzmann distribution or an incoherent mixture of number states."""


@dataclass(frozen=True)
class ICBroadening(HarmonicBroadening):
    """Normalized resonance density with Gaussian sigma or Lorentzian HWHM in cm⁻¹."""


@dataclass(frozen=True)
class ICChannel:
    """Two same-spin surfaces with Q_f = J Q_i + K and a constant derivative coupling.

    Frequencies and the electronic-minima gap are in Hartree. The latter is
    final minus initial, before the zero-point correction. ``derivative_couplings_au``
    contains <el_f|∂/∂Q_i|el_i> in the initial surface's signed mass-weighted
    modes, in 1/(sqrt(electron mass) * bohr). A complex vector can encode a
    common electronic phase. The nuclear operator is -sum_j d_j ∂/∂Q_i,j.
    """

    initial_frequencies_hartree: ArrayLike
    final_frequencies_hartree: ArrayLike
    electronic_gap_hartree: float = field(kw_only=True)
    derivative_couplings_au: ArrayLike = field(kw_only=True)
    rotation: ArrayLike | None = None
    shift_au: ArrayLike | None = None
    initial_state: str = "S1"
    final_state: str = "S0"
    initial_mode_labels: tuple[str, ...] | None = None
    final_mode_labels: tuple[str, ...] | None = None
    energy_reference: str | None = None
    source: str | None = None

    def __post_init__(self):
        initial = _real_array(self.initial_frequencies_hartree, "initial frequencies")
        if initial.ndim != 1:
            raise ValueError("initial frequencies must be a vector")
        n = initial.size
        final = _shape(self.final_frequencies_hartree, (n,), "final frequencies")
        if np.any(initial <= 0) or np.any(final <= 0):
            raise ValueError("harmonic frequencies must be strictly positive")
        rotation = _shape(np.eye(n) if self.rotation is None else self.rotation, (n, n), "rotation")
        if not np.allclose(rotation.T @ rotation, np.eye(n), atol=1e-8, rtol=0):
            raise ValueError("rotation must be an orthogonal square Duschinsky matrix")
        _labels((self.initial_state, self.final_state), 2, "initial and final states")
        for name in ("energy_reference", "source"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string")
        values = {
            "initial_frequencies_hartree": _shape(initial, (n,), "initial frequencies"),
            "final_frequencies_hartree": final,
            "electronic_gap_hartree": float(_shape(self.electronic_gap_hartree, (), "electronic gap")),
            "derivative_couplings_au": _shape(self.derivative_couplings_au, (n,), "derivative_couplings_au",
                                              complex_allowed=True),
            "rotation": rotation,
            "shift_au": _shape(np.zeros(n) if self.shift_au is None else self.shift_au, (n,), "shift_au"),
        }
        for name in ("initial_mode_labels", "final_mode_labels"):
            labels = getattr(self, name)
            values[name] = _labels(tuple(str(mode + 1) for mode in range(n)) if labels is None else labels, n, name)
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
        zero = np.zeros(1, dtype=complex)
        ladder = self.derivative_couplings_au * np.sqrt(self.initial_frequencies_hartree / 2)
        return _LinearOperator(zero, zero, ladder[:, None], lowering_sign=-1)


def prepare_ic_channel(
    initial_mol: Mole,
    final_mol: Mole,
    initial_hessian: ArrayLike,
    final_hessian: ArrayLike,
    *,
    initial_energy_hartree: float,
    final_energy_hartree: float,
    initial_gradient: ArrayLike,
    final_gradient: ArrayLike,
    derivative_couplings_au: ArrayLike | None = None,
    cartesian_derivative_couplings_per_bohr: ArrayLike | None = None,
    masses_amu: ArrayLike | None = None,
    stationary_tolerance: float = 1e-5,
    subspace_tolerance: float = 1e-3,
    **channel_labels,
) -> ICChannel:
    """Prepare an IC channel from completed stationary surfaces and supplied NACs.

    Both Mole inputs must use matching ordered atoms and isotopes. Provide
    energies in a common total electronic reference and derivatives of each
    surface in its Mole's own frame (Hartree/bohr and Hartree/bohr²).
    Couplings must be for the tracked pair <el_f|∂|el_i> at the initial geometry
    and in a common phase. Supply either the adapter's signed initial normal
    mode components or Cartesian components of shape (natm, 3), in inverse
    bohr and in the initial Mole's native frame. This function projects the
    supplied NACs to obtain signed initial normal components.
    """
    from .pyscf_adapter import _adiabatic_hessian_parameters

    if (derivative_couplings_au is None) == (cartesian_derivative_couplings_per_bohr is None):
        raise ValueError("provide either initial normal-mode or initial Cartesian derivative couplings")
    geometry = _adiabatic_hessian_parameters(
        initial_mol, final_mol, initial_hessian, final_hessian,
        ground_energy_hartree=initial_energy_hartree, excited_energy_hartree=final_energy_hartree,
        ground_gradient=initial_gradient, excited_gradient=final_gradient, masses_amu=masses_amu,
        stationary_tolerance=stationary_tolerance, subspace_tolerance=subspace_tolerance,
        surface_labels=("initial", "final"),
    )
    if cartesian_derivative_couplings_per_bohr is not None:
        cartesian = _shape(cartesian_derivative_couplings_per_bohr, (initial_mol.natm, 3),
                           "initial Cartesian derivative couplings", complex_allowed=True)
        derivative_couplings_au = np.einsum("kax,ax->k", geometry.ground_cartesian_mode_derivatives_au, cartesian)
    return ICChannel(
        geometry.ground_frequencies_hartree, geometry.excited_frequencies_hartree,
        electronic_gap_hartree=float(final_energy_hartree) - float(initial_energy_hartree),
        derivative_couplings_au=derivative_couplings_au, rotation=geometry.rotation, shift_au=geometry.shift_au,
        **channel_labels,
    )


def prepare_tda_ic_channel(
    initial_mol: Mole, final_mol: Mole, initial_hessian: ArrayLike, final_hessian: ArrayLike,
    *, coupling: TDAPairDerivativeCoupling, **surface_data,
) -> ICChannel:
    """Project a qualified analytic pair NAC at the kinetic initial minimum.

    The remaining surface data are the energies, gradients, and optional
    controls and labels accepted by ``prepare_ic_channel``. Root indices
    refer to the electronic manifold solved at the initial geometry. Custom
    state names are allowed. Conventional S or T labels must identify
    distinct excited states in the selected spin manifold.
    """
    from .tda_derivative_coupling import TDAPairDerivativeCoupling

    if not isinstance(coupling, TDAPairDerivativeCoupling):
        raise TypeError("coupling must be a TDAPairDerivativeCoupling")
    coupling._frame.require_match(initial_mol)
    manifold = "S" if coupling.singlet else "T"
    surface_data.setdefault("initial_state", f"{manifold}{coupling.initial_root + 1}")
    surface_data.setdefault("final_state", f"{manifold}{coupling.final_root + 1}")
    initial = _canonical_state_label(surface_data["initial_state"])
    final = _canonical_state_label(surface_data["final_state"])
    if any(state is not None and (state[0] != manifold or state[1] == 0) for state in (initial, final)):
        raise ValueError(f"canonical IC state labels must denote excited {manifold} states for this NAC")
    if initial is not None and initial == final:
        raise ValueError("canonical IC state labels must identify distinct states")
    surface_data.setdefault("source", "Analytic CPU PySCF restricted TDA same-spin pair")
    return prepare_ic_channel(
        initial_mol, final_mol, initial_hessian, final_hessian,
        cartesian_derivative_couplings_per_bohr=coupling.cartesian_per_bohr, **surface_data,
    )


@dataclass(frozen=True)
class ICResult:
    """Internal-conversion rate in s⁻¹ with resonance convergence diagnostics."""

    channel: ICChannel
    preparation: ICPreparation
    broadening: ICBroadening
    method: str
    rate_s_inverse: float
    converged: bool
    diagnostics: dict

    def to_dict(self):
        channel = self.channel
        return {
            "process": "internal conversion",
            "initial_state": channel.initial_state,
            "final_state": channel.final_state,
            "energy_reference": channel.energy_reference,
            "source": channel.source,
            "gap_convention": "final minus initial",
            "electronic_gap_hartree": channel.electronic_gap_hartree,
            "zero_point_correction_hartree": channel.zero_point_correction_hartree,
            "gap_00_hartree": channel.gap_00_hartree,
            "gap_00_cm_inverse": channel.gap_00_hartree * HARTREE_TO_WAVENUMBER,
            "derivative_coupling_units": "1/(sqrt(electron mass) * bohr)",
            "derivative_coupling_origin": "initial minimum",
            "initial_mode_labels": list(channel.initial_mode_labels),
            "final_mode_labels": list(channel.final_mode_labels),
            "preparation": self.preparation.to_dict(),
            "broadening": self.broadening.to_dict(),
            "method": self.method,
            "rate_s_inverse": self.rate_s_inverse,
            "converged": self.converged,
            "diagnostics": self.diagnostics,
        }


def run_prepared_ic(
    channel: ICChannel,
    *,
    preparation: ICPreparation = ICPreparation(),
    broadening: ICBroadening,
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
) -> ICResult:
    """Evaluate the first-order derivative-coupling rate at the supplied linewidth.

    Sum mode amplitudes before squaring, then sum the initial populations
    incoherently. The correlation path sums all final levels and checks time
    sampling and residual tails. The explicit path uses total occupation
    cutoffs and bounds omitted coupling strength. Finite widths define the
    resonance kernel in both methods.
    """
    if not isinstance(channel, ICChannel) or not isinstance(preparation, ICPreparation) or not isinstance(broadening, ICBroadening):
        raise TypeError("expected ICChannel, ICPreparation and ICBroadening")
    operator = channel._operator()
    rate, converged, diagnostics = _run_rate(
        channel, preparation, broadening, operator, method=method,
        initial_max_quanta=initial_max_quanta, final_max_quanta=final_max_quanta, max_overlaps=max_overlaps,
        time_step_inverse_cm=time_step_inverse_cm, time_window_inverse_cm=time_window_inverse_cm,
        max_time_points=max_time_points, max_projection_states=max_projection_states,
        convergence_rtol=convergence_rtol, convergence_atol_s_inverse=convergence_atol_s_inverse,
    )
    for key in (
        "integrated_strength_hartree2", "retained_strength_hartree2", "omitted_rate_bound_s_inverse",
        "incommensurate_grid_change_s_inverse", "step_halving_change_s_inverse", "window_doubling_change_s_inverse",
        "analytic_time_tail_bound_s_inverse", "convergence_error_s_inverse",
    ):
        if diagnostics.get(key) is not None:
            diagnostics[key] = diagnostics[key][-1][0]
    diagnostics.pop("term_order")
    if diagnostics["accepting_state_window"] == "exact origin and sidebands":
        diagnostics["accepting_state_window"] = "exact one-quantum sidebands"
    value = float(rate[-1, 0])
    if method == "correlation" and not converged:
        from .ic_correlation import _tilted_ic_rate

        tighter = _tilted_ic_rate(
            channel, preparation, broadening, operator, value, diagnostics,
            time_step=time_step_inverse_cm, time_window=time_window_inverse_cm,
            max_time_points=max_time_points, max_projection_states=max_projection_states,
        )
        if tighter is not None:
            value, details = tighter
            diagnostics.update(details)
            converged = True
    return ICResult(channel, preparation, broadening, method, value, converged, diagnostics)


_ARCHIVE_FORMAT = "pyscf_esd.ic_channel"
_ARRAYS = ("initial_frequencies_hartree", "final_frequencies_hartree", "derivative_couplings_au", "rotation", "shift_au")
_METADATA = ("electronic_gap_hartree", "initial_state", "final_state", "initial_mode_labels", "final_mode_labels",
             "energy_reference", "source")


def save_ic_channel(path, channel: ICChannel):
    """Atomically save a numeric prepared channel, preserving complex couplings."""
    from ._npz_io import _atomic_savez

    if not isinstance(channel, ICChannel):
        raise TypeError("channel must be an ICChannel")
    metadata = {name: getattr(channel, name) for name in _METADATA}
    metadata.update(format=_ARCHIVE_FORMAT, schema_version=1)
    arrays = {name: getattr(channel, name) for name in _ARRAYS}
    _atomic_savez(path, metadata=np.array(json.dumps(metadata, allow_nan=False)), **arrays)


def load_ic_channel(path) -> ICChannel:
    """Load a versioned numeric prepared channel without PySCF or pickle."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if not isinstance(metadata, dict) or metadata.pop("format", None) != _ARCHIVE_FORMAT:
                raise ValueError("expected a prepared IC channel archive")
            version = metadata.pop("schema_version", None)
            if type(version) is not int or version != 1:
                raise ValueError("unsupported IC channel archive version")
            expected = {*_ARRAYS, "metadata"}
            if set(metadata) != set(_METADATA) or set(archive.files) != expected or len(archive.files) != len(expected):
                raise ValueError("invalid IC channel archive fields")
            return ICChannel(**metadata, **{name: archive[name] for name in _ARRAYS})
    except (KeyError, TypeError, EOFError, BadZipFile, AttributeError) as exc:
        raise ValueError("invalid or incomplete IC channel archive") from exc
