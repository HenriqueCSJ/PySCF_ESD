"""Persist the numerical harmonic model independently of electronic solver state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
import json
import os
from typing import TYPE_CHECKING
from zipfile import BadZipFile
from zlib import error as CompressionError

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._npz_io import _atomic_savez
from .pyscf_adapter import AdiabaticHessianParameters, VerticalGradientParameters
from .vibronic_properties import harmonic_model_properties

if TYPE_CHECKING:
    from .workflow import VibronicResult


_FORMAT = "pyscf_esd.harmonic_model"
_SCHEMA_VERSION = 1
_CONVENTIONS = {
    "energy_and_vibrational_quanta": "hartree",
    "gap_00": "excited minus ground, including zero-point energies",
    "normal_coordinates_and_shift": "sqrt(electron mass) * bohr",
    "coordinate_map": "Q_excited = rotation @ Q_ground + shift_au",
    "cartesian_coordinates": "bohr, common ground Cartesian frame in listed atom order",
    "cartesian_alignment": "R_excited_native @ excited_alignment_rotation + excited_alignment_translation_bohr",
    "cartesian_mode_derivatives": "1 / sqrt(electron mass), signed modes in frequency-array order",
    "atom_masses": "unified atomic mass unit",
    "transition_dipole": "real length gauge, e * bohr, in the common ground Cartesian frame",
    "dipole_derivatives": "e / sqrt(electron mass), signed modes of the expansion origin",
    "phase": "each dipole and its derivative share one real electronic phase",
    "dipole_origins": "ground for absorption and shared expansion; excited for explicit emission",
}
_PARAMETER_NAMES = (
    "ground_frequencies_hartree", "excited_frequencies_hartree", "gap_00_hartree",
    "rotation", "shift_au", "ground_cartesian_mode_derivatives_au", "excited_cartesian_mode_derivatives_au",
    "excited_alignment_rotation", "excited_alignment_translation_bohr", "subspace_singular_values",
    "rotation_correction_norm", "displacement_norm_au", "displacement_projection_residual_au",
)
_OPTIONAL_OPERATORS = ("dipole_derivatives_au", "emission_transition_dipole_au", "emission_dipole_derivatives_au")
_REQUIRED_MEMBERS = {"metadata_json", "transition_dipole_au", *_PARAMETER_NAMES}


@dataclass(frozen=True)
class PreparedHarmonicModel:
    """Numeric AH inputs, optional per-process amplitudes and archive metadata."""

    parameters: AdiabaticHessianParameters
    transition_dipole_au: NDArray[np.float64]
    metadata: dict
    dipole_derivatives_au: NDArray[np.float64] | None = None
    emission_transition_dipole_au: NDArray[np.float64] | None = None
    emission_dipole_derivatives_au: NDArray[np.float64] | None = None

    def run(self, **nuclear_options) -> VibronicResult:
        """Replay sticks or all-quanta profiles and moments using `run_prepared_ah` options."""
        from .workflow import WorkflowIncomplete, run_prepared_ah

        def record_source(diagnostics):
            diagnostics["harmonic_archive"] = self.metadata
            diagnostics["electronic_validation"] = self.metadata["electronic_validation"]
            source = self.metadata["source"]
            for key in ("atom_symbols", "atom_masses_amu", "ground_coordinates_bohr", "excited_coordinates_bohr"):
                if key in source:
                    diagnostics[key] = source[key]
            if self.metadata["electronic_validation"] == "workflow_prepared":
                for key in (
                    "settings", "settings_requested", "reference_attempts", "electronic_backend", "solvent",
                    "reference_target_index", "electronic", "ground_hessian_asymmetry_hartree_per_bohr2",
                ):
                    if key in source:
                        diagnostics[key] = source[key]
                direct_dipole = source.get("direct_transition_dipole_at_excited_au")
                if direct_dipole is not None:
                    diagnostics["harmonic_reference"] = harmonic_model_properties(
                        self.parameters, dipole_derivatives_au=self.dipole_derivatives_au,
                        transition_dipole_at_ground_au=self.transition_dipole_au,
                        direct_transition_dipole_at_excited_au=direct_dipole,
                    )
            if self.metadata["source_model"] == "vg":
                diagnostics["model_used"] = "vg"
                diagnostics["gap_00_hartree"] = self.parameters.gap_00_hartree
                diagnostics["vibronic_terms"]["duschinsky"] = False
                diagnostics["harmonic_reference"].pop("duschinsky_rows_excited_columns_ground")

        try:
            result = run_prepared_ah(
                self.parameters, self.transition_dipole_au, electronic_method=self.metadata["electronic_method"],
                dipole_derivatives_au=self.dipole_derivatives_au,
                emission_transition_dipole_au=self.emission_transition_dipole_au,
                emission_dipole_derivatives_au=self.emission_dipole_derivatives_au,
                **nuclear_options,
            )
        except WorkflowIncomplete as error:
            record_source(error.diagnostics)
            raise
        record_source(result.diagnostics)
        return replace(result, model_requested=self.metadata["source_model"], model_used=result.diagnostics["model_used"])


def _model_metadata(electronic_method, *, source_model, electronic_validation, source):
    if not isinstance(electronic_method, str) or not electronic_method.strip():
        raise ValueError("electronic_method must identify the preparation method")
    return {
        "format": _FORMAT,
        "schema_version": _SCHEMA_VERSION,
        "conventions": _CONVENTIONS,
        "source_model": source_model,
        "electronic_method": electronic_method.strip(),
        "electronic_validation": electronic_validation,
        "archive_exporter_versions": {"pyscf-esd": _installed_version("pyscf-esd") or "source", "numpy": np.__version__},
        "source": dict(source) if source is not None else {},
    }


def _installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _backend_versions(backend):
    packages = ("pyscf",)
    if backend == "gpu":
        packages += tuple(
            package + suffix
            for package in ("gpu4pyscf", "gpu4pyscf-libxc")
            for suffix in ("", "-cuda11x", "-cuda12x", "-cuda13x")
        )
    return {package: installed for package in packages if (installed := _installed_version(package)) is not None}


def _real_array(value, name, *, shape=None):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _validate_metadata(metadata):
    if not isinstance(metadata, dict) or metadata.get("format") != _FORMAT:
        raise ValueError("unrecognized harmonic archive format")
    version = metadata.get("schema_version")
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ValueError(f"unsupported harmonic archive version: {version!r}")
    if metadata.get("conventions") != _CONVENTIONS:
        raise ValueError("invalid harmonic archive units or conventions")
    if (metadata.get("source_model") not in ("ah", "vg")
            or metadata.get("electronic_validation") not in ("caller_supplied", "workflow_prepared")
            or not isinstance(metadata.get("electronic_method"), str) or not metadata["electronic_method"].strip()
            or not isinstance(metadata.get("source"), dict)):
        raise ValueError("invalid harmonic archive source metadata")
    source = metadata["source"]
    if metadata["electronic_validation"] == "workflow_prepared" and not isinstance(source.get("electronic"), dict):
        raise ValueError("invalid workflow electronic qualification metadata")


def _validated_arrays(values, metadata):
    ground = _real_array(values["ground_frequencies_hartree"], "ground_frequencies_hartree")
    if ground.ndim != 1:
        raise ValueError("ground_frequencies_hartree must be a vector")
    modes = ground.size
    vectors = _real_array(values["ground_cartesian_mode_derivatives_au"], "ground_cartesian_mode_derivatives_au")
    if vectors.ndim != 3 or vectors.shape[0] != modes or vectors.shape[1] < 1 or vectors.shape[2] != 3:
        raise ValueError("ground_cartesian_mode_derivatives_au must have shape (n_modes, n_atoms, 3)")
    shapes = {
        "excited_frequencies_hartree": (modes,), "gap_00_hartree": (), "rotation": (modes, modes),
        "shift_au": (modes,), "excited_cartesian_mode_derivatives_au": vectors.shape,
        "excited_alignment_rotation": (3, 3), "excited_alignment_translation_bohr": (3,),
        "subspace_singular_values": (modes,), "rotation_correction_norm": (),
        "displacement_norm_au": (), "displacement_projection_residual_au": (),
        "transition_dipole_au": (3,), "dipole_derivatives_au": (modes, 3),
        "emission_transition_dipole_au": (3,), "emission_dipole_derivatives_au": (modes, 3),
    }
    arrays = {name: _real_array(values[name], name, shape=shape) for name, shape in shapes.items() if name in values}
    arrays.update(ground_frequencies_hartree=ground, ground_cartesian_mode_derivatives_au=vectors)
    if np.any(ground <= 0) or np.any(arrays["excited_frequencies_hartree"] <= 0) or arrays["gap_00_hartree"] <= 0:
        raise ValueError("harmonic frequencies and the absorption 0-0 gap must be positive")
    rotation = arrays["rotation"]
    alignment = arrays["excited_alignment_rotation"]
    if not np.allclose(rotation.T @ rotation, np.eye(modes), rtol=0, atol=1e-8):
        raise ValueError("rotation must be an orthogonal Duschinsky matrix")
    if not np.allclose(alignment.T @ alignment, np.eye(3), rtol=0, atol=1e-8) or np.linalg.det(alignment) <= 0:
        raise ValueError("excited_alignment_rotation must be a proper Cartesian rotation")
    singular = arrays["subspace_singular_values"]
    if np.any(singular <= 0) or np.any(singular > 1 + 1e-8) or any(arrays[name] < 0 for name in (
        "rotation_correction_norm", "displacement_norm_au", "displacement_projection_residual_au",
    )):
        raise ValueError("invalid harmonic subspace diagnostics")
    if "emission_dipole_derivatives_au" in arrays and "emission_transition_dipole_au" not in arrays:
        raise ValueError("emission dipole derivatives require an emission transition dipole")
    if metadata["source_model"] == "vg" and (
        not np.array_equal(ground, arrays["excited_frequencies_hartree"])
        or not np.array_equal(rotation, np.eye(modes))
    ):
        raise ValueError("a VG model must use identical curvatures and an identity coordinate rotation")
    _validate_atom_metadata(metadata["source"], vectors.shape[1])
    if "direct_transition_dipole_at_excited_au" in metadata["source"]:
        name = "direct_transition_dipole_at_excited_au"
        _real_array(metadata["source"][name], name, shape=(3,))
    return arrays


def _validate_atom_metadata(source, atoms):
    if "atom_symbols" in source:
        symbols = source["atom_symbols"]
        if (not isinstance(symbols, (list, tuple)) or len(symbols) != atoms
                or any(not isinstance(symbol, str) or not symbol.strip() for symbol in symbols)):
            raise ValueError("atom_symbols must describe each atom in the model")
    if "atom_masses_amu" in source:
        masses = _real_array(source["atom_masses_amu"], "atom_masses_amu", shape=(atoms,))
        if np.any(masses <= 0):
            raise ValueError("atom_masses_amu must be positive")
    for name in ("ground_coordinates_bohr", "excited_coordinates_bohr"):
        if name in source:
            _real_array(source[name], name, shape=(atoms, 3))


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__} as harmonic archive metadata")


def _write_harmonic_model(path, model):
    _validate_metadata(model.metadata)
    if not isinstance(model.parameters, AdiabaticHessianParameters):
        raise ValueError("supply AdiabaticHessianParameters from prepared electronic data")
    values = {name: getattr(model.parameters, name) for name in _PARAMETER_NAMES}
    values["transition_dipole_au"] = model.transition_dipole_au
    for name in _OPTIONAL_OPERATORS:
        value = getattr(model, name)
        if value is not None:
            values[name] = value
    arrays = _validated_arrays(values, model.metadata)
    metadata = json.dumps(model.metadata, ensure_ascii=False, allow_nan=False, default=_json_value).encode("utf-8")
    _atomic_savez(path, metadata_json=np.frombuffer(metadata, dtype=np.uint8), **arrays)


def save_harmonic_model(
    path: str | os.PathLike, parameters: AdiabaticHessianParameters, transition_dipole_au: ArrayLike, *,
    electronic_method: str, dipole_derivatives_au: ArrayLike | None = None,
    emission_transition_dipole_au: ArrayLike | None = None, emission_dipole_derivatives_au: ArrayLike | None = None,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Atomically write prepared AH inputs as a versioned numeric NPZ archive.

    The optional source metadata may include atom symbols, effective isotope
    masses, aligned coordinates and caller-supplied qualification evidence.
    Dipole inputs have the same interpretation as in `run_prepared_ah`.
    The parent directory must exist. A successful write replaces the destination.
    """
    header = _model_metadata(
        electronic_method, source_model="ah", electronic_validation="caller_supplied", source=metadata,
    )
    _write_harmonic_model(path, PreparedHarmonicModel(
        parameters, transition_dipole_au, header, dipole_derivatives_au,
        emission_transition_dipole_au, emission_dipole_derivatives_au,
    ))


def load_harmonic_model(path: str | os.PathLike) -> PreparedHarmonicModel:
    """Load and validate a numeric harmonic archive with pickle disabled."""
    try:
        with open(path, "rb") as stream, np.load(stream, allow_pickle=False) as data:
            names = set(data.files)
            if len(names) != len(data.files) or not _REQUIRED_MEMBERS <= names <= _REQUIRED_MEMBERS.union(_OPTIONAL_OPERATORS):
                raise ValueError("invalid harmonic archive members")
            encoded = data["metadata_json"]
            if not isinstance(encoded, np.ndarray) or encoded.dtype != np.uint8 or encoded.ndim != 1:
                raise ValueError("metadata_json must contain a UTF-8 byte vector")
            metadata = json.loads(encoded.tobytes().decode("utf-8"))
            _validate_metadata(metadata)
            # Reject nonfinite JSON numbers even in optional source diagnostics.
            json.dumps(metadata, allow_nan=False)
            arrays = _validated_arrays({name: data[name] for name in names - {"metadata_json"}}, metadata)
    except (ValueError, TypeError, KeyError, OSError, EOFError, BadZipFile, CompressionError) as error:
        raise ValueError(f"cannot read harmonic archive {path}: {error}") from error

    for array in arrays.values():
        array.setflags(write=False)
    parameters = AdiabaticHessianParameters(**{
        name: arrays[name].item() if arrays[name].ndim == 0 else arrays[name] for name in _PARAMETER_NAMES
    })
    return PreparedHarmonicModel(
        parameters, arrays["transition_dipole_au"], metadata,
        **{name: arrays.get(name) for name in _OPTIONAL_OPERATORS},
    )


def run_harmonic_archive(path: str | os.PathLike, **nuclear_options) -> VibronicResult:
    """Load a saved harmonic model and run the prepared nuclear workflow."""
    return load_harmonic_model(path).run(**nuclear_options)


def _vg_as_ah(model: VerticalGradientParameters) -> AdiabaticHessianParameters:
    """Encode the VG model as equal curvatures with a displaced S1 origin."""
    modes = len(model.frequencies_hartree)
    return AdiabaticHessianParameters(
        ground_frequencies_hartree=model.frequencies_hartree, excited_frequencies_hartree=model.frequencies_hartree,
        gap_00_hartree=model.gap_00_hartree, rotation=np.eye(modes), shift_au=model.shift_au,
        ground_cartesian_mode_derivatives_au=model.cartesian_mode_derivatives_au,
        excited_cartesian_mode_derivatives_au=model.cartesian_mode_derivatives_au,
        excited_alignment_rotation=np.eye(3), excited_alignment_translation_bohr=np.zeros(3),
        subspace_singular_values=np.ones(modes), rotation_correction_norm=0.0,
        displacement_norm_au=float(np.linalg.norm(model.shift_au)), displacement_projection_residual_au=0.0,
    )
