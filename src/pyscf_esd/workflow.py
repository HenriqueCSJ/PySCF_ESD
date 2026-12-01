"""The public analytic-first workflow for closed-shell singlet spectroscopy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
import json
from math import isfinite
from numbers import Integral, Real
from os import PathLike
from pathlib import Path
from typing import Callable, Literal, Sequence
from zipfile import BadZipFile

import numpy as np
from numpy.typing import ArrayLike

from ._output import report_progress
from .anharmonic import AnharmonicSpectrum
from .cpu import (
    ElectronicConvergenceError, ReferenceStabilityUnresolvedError, Settings, UnstableReferenceError,
    _pcm_settings, _singlet_root_properties,
)
from .geometry_optimization import _checkpoint_runtime, _json as _checkpoint_json, select_optimizer
from .harmonic import HarmonicSpectrum, _harmonic_state_count
from .harmonic_archive import PreparedHarmonicModel, _backend_versions, _model_metadata, _vg_as_ah, _write_harmonic_model
from .harmonic_moments import photon_moment_report
from .harmonic_trace_moments import HarmonicTraceMoments, harmonic_trace_moments
from .pyscf_adapter import AdiabaticHessianParameters, _as_real_array
from .state_tracking import StateTrackingError
from .thermal_separable import ThermalSeparableSpectrum, thermal_harmonic_spectrum
from .vibronic_properties import condon_ht_properties, harmonic_deformation_check, harmonic_model_properties


DEFAULT_SETTINGS = Settings("def2-tzvpd", "pbe0")
DEFAULT_MAX_QUANTA = 32
_HARMONIC_MODELS = {"ah_fc", "ah_ht", "vg"}
_GAUSSIAN_FWHM_PER_SIGMA = float(np.sqrt(8 * np.log(2)))


class WorkflowIncomplete(ValueError):
    """The requested model could not qualify a predicted spectrum."""

    def __init__(
        self, message: str, diagnostics: dict, partial_spectra: dict[str, HarmonicSpectrum] | None = None,
        *, partial_profiles: dict[str, ThermalSeparableSpectrum] | None = None,
        partial_moments: dict[str, HarmonicTraceMoments] | None = None,
    ):
        super().__init__(message)
        self.diagnostics = diagnostics
        self.partial_spectra = {} if partial_spectra is None else partial_spectra
        self.partial_profiles = {} if partial_profiles is None else partial_profiles
        self.partial_moments = {} if partial_moments is None else partial_moments


@dataclass(frozen=True)
class VibronicResult:
    """Predicted sticks or all-quanta profiles and moments for the chosen model."""

    model_requested: str
    model_used: str
    spectra: dict[str, HarmonicSpectrum | AnharmonicSpectrum]
    diagnostics: dict
    profiles: dict[str, ThermalSeparableSpectrum] = field(default_factory=dict)
    moments: dict[str, HarmonicTraceMoments] = field(default_factory=dict)

    @property
    def physical_properties(self) -> dict:
        """Quantitative properties of the retained spectrum and its input model."""
        from .spectral_properties import summarize_spectral_properties

        engine = self.diagnostics.get("spectral_engine", "sticks")
        if engine == "trace":
            properties = self._trace_properties()
        else:
            assignment = {
                "ah_fc": "harmonic_quanta",
                "ah_ht": "harmonic_quanta",
                "vg": "harmonic_quanta",
                "anharmonic_ht": "vci_dominant_harmonic_labels",
                "anharmonic_direct_diatomic": "dvr_levels",
            }.get(self.model_used)
            properties = summarize_spectral_properties(
                self.spectra, spectral_status=self.diagnostics.get("spectral_status"),
                temperature_kelvin=self.diagnostics.get("temperature_kelvin"),
                assignment_scheme=assignment,
                target_coverage=self.diagnostics.get("target_coverage") if self.model_used in _HARMONIC_MODELS else None,
            )
        properties["model_used"] = self.model_used
        properties["spectral_engine"] = engine
        if engine == "sticks" and "target_coverage" in self.diagnostics:
            properties["target_coverage"] = self.diagnostics["target_coverage"]
        for key in ("reference_target_index", "atom_symbols", "electronic_method", "electronic_validation"):
            if key in self.diagnostics:
                properties[key] = self.diagnostics[key]
        for process, spectrum in self.spectra.items():
            retained = self.diagnostics.get("retained_basis", {}).get(process)
            if retained is not None:
                properties["spectra"][process]["retained_basis"] = {
                    key: retained[key] for key in ("initial_max_quanta", "final_max_quanta")
                }
            decomposition = condon_ht_properties(spectrum, process)
            if decomposition is not None:
                properties["spectra"][process]["condon_herzberg_teller"] = decomposition
        electronic = self.diagnostics.get("electronic", {})
        structure = {key: self.diagnostics[key] for key in (
            "atom_symbols", "atom_masses_amu", "ground_coordinates_bohr", "excited_coordinates_bohr",
        ) if key in self.diagnostics}
        if structure:
            structure["frame"] = "Cartesian coordinates in bohr, in atom order."
            if "excited_coordinates_bohr" in structure and self.diagnostics.get("electronic_validation") == "workflow_prepared":
                structure["frame"] += " The excited minimum is aligned to the ground frame."
            properties["molecular_structure"] = structure
        electronic_model = {key: self.diagnostics[source] for key, source in (
            ("backend", "electronic_backend"), ("solvent", "solvent"),
        ) if source in self.diagnostics}
        settings = self.diagnostics.get("settings", {})
        electronic_model.update({key: settings[source] for key, source in (
            ("functional", "xc"), ("basis", "basis"), ("charge", "charge"),
        ) if source in settings})
        if "reference_target_index" in self.diagnostics:
            electronic_model["reference_singlet_root"] = self.diagnostics["reference_target_index"] + 1
        if "solvent_parameters" in electronic:
            electronic_model["solvent_parameters"] = electronic["solvent_parameters"]
        if electronic_model:
            properties["electronic_model"] = electronic_model
        for name in ("electronic_relaxation", "harmonic_reference", "electronic_states"):
            source = electronic if name in electronic else self.diagnostics
            if name in source:
                properties[name] = source[name]
        if "electronic_states" in properties:
            properties["electronic_states_convention"] = (
                "One-based singlet roots in energy order at each geometry. Oscillator strengths are dimensionless "
                "ground-to-root vertical transitions. The selected dipole is a signed length-gauge vector "
                "in e·bohr in the common ground Cartesian frame."
            )
            if any("dominant_orbital_pairs_by_root" in state for state in properties["electronic_states"].values()):
                properties["electronic_states_convention"] += (
                    " Each root lists up to five occupied-to-virtual pairs with the largest squared TDA amplitudes, "
                    "normalized over all pairs of that root. Both MO indices are absolute and one-based within "
                    "the canonical restricted reference at that geometry. The weights are invariant to the root "
                    "phase and can change under rotations among degenerate orbitals or degenerate roots."
                )
        tracking = {key: electronic[key] for key in (
            "minimum_tracking_overlap", "minimum_tracking_gap_hartree",
        ) if electronic.get(key) is not None}
        if "tracked_root_indices" in electronic:
            tracking["visited_singlet_roots"] = [root + 1 for root in electronic["tracked_root_indices"]]
        if "root_following" in electronic:
            tracking["root_following"] = electronic["root_following"]
        if tracking:
            properties["state_tracking"] = tracking
        optimizations = {
            name: electronic[f"{name}_optimization"] for name in ("ground", "excited")
            if f"{name}_optimization" in electronic
        }
        if optimizations:
            properties["geometry_optimization"] = optimizations
        if "anharmonic" in self.diagnostics:
            properties["anharmonic"] = _anharmonic_properties(self.diagnostics["anharmonic"])
        if self.model_used == "vg":
            vg = {key: electronic[key] for key in (
                "center_ground_energy_hartree", "vertical_excitation_hartree", "reorganization_energy_hartree",
            ) if key in electronic}
            if vg:
                properties["vertical_gradient"] = vg
        if "electronic_relaxation" in properties and "harmonic_reference" in properties:
            properties["harmonic_cross_minimum_check"] = harmonic_deformation_check(
                properties["electronic_relaxation"], properties["harmonic_reference"],
            )
        return properties

    def _trace_properties(self) -> dict:
        bands = {}
        for direction, status in self.diagnostics.get("spectral_status", {}).items():
            band = {
                "representation": "all_quanta_harmonic_trace",
                "coverage_status": status,
                **self.diagnostics["trace_status"][direction],
            }
            if direction in self.profiles:
                profile = self.profiles[direction].physical_properties
                # The integrated grid estimates do not set the status of the
                # unbroadened moments or their derived absolute observables.
                band["profile"] = {key: profile[key] for key in (
                    "line_scope", "origin_00_energy", "pre_broadening_centroid_energy", "gaussian_grid", "coverage",
                )}
            if direction in self.moments:
                band["trace_moments"] = self.moments[direction].physical_properties
            bands[direction] = band
        return {
            "schema_version": 1,
            "temperature_kelvin": self.diagnostics.get("temperature_kelvin"),
            "trace_settings": self.diagnostics.get("trace_settings"),
            "spectra": bands,
            "line_scope": "The all-quanta trace includes the full harmonic thermal ensemble. "
                          "Gaussian profiles apply photon weights before broadening. "
                          "Absolute integrated observables are derived from separately qualified unbroadened moments.",
        }


def _anharmonic_properties(diagnostics):
    report = {key: diagnostics[key] for key in (
        "status", "policy", "solver", "dipole_model", "known_scope", "energy_evaluations", "vci_basis",
        "minimum_coordinates_sqrt_electron_mass_bohr", "kinetic_coefficient_au",
    ) if key in diagnostics}
    if diagnostics.get("reasons"):
        report["reasons"] = diagnostics["reasons"]
    for surface, data in diagnostics.get("surfaces", {}).items():
        summary = {key: data[key] for key in (
            "possible_mode_pairs", "planned_probed_mode_pairs", "possible_mode_triples", "planned_probed_mode_triples",
        ) if key in data}
        if "axis_cuts" in data:
            summary["axis_fits"] = [{**cut, "mode": cut["mode"] + 1} for cut in data["axis_cuts"]]
            summary["mode_convention"] = "One-based modes. The cubic and quartic coefficients use x = sqrt(omega) Q."
        for kind in ("pair_probes", "triple_probes"):
            if kind in data:
                probes = data[kind]
                holdouts = [p["max_holdout_residual_hartree"] for p in probes if "max_holdout_residual_hartree" in p]
                summary[kind] = {
                    "probed_count": len(probes),
                    "corrected_modes": [[i + 1 for i in p["modes"]] for p in probes if p["corrected"]],
                    "max_holdout_residual_hartree": max(holdouts, default=None),
                }
        if data.get("multimode_audit"):
            summary["max_multimode_residual_hartree"] = max(p["abs_residual_hartree"] for p in data["multimode_audit"])
        if summary:
            report.setdefault("surfaces", {})[surface] = summary
    for direction, convergence in diagnostics.get("spectrum", {}).items():
        # Successful VCI and DVR solves retain small convergence records. DVR trial histories
        # and raw potential samples stay in the preparation diagnostics.
        record = dict(convergence)
        if "initial_vci" in record:
            record.pop("thermal_partition", None)  # Already included in the initial-state record.
        report.setdefault("spectrum", {})[direction] = record
    if "interpolation" in diagnostics and "spectrum" not in report:
        report["interpolation"] = diagnostics["interpolation"]
    return report


def _affordable_harmonic_bases(spectrum, temperature, max_quanta, max_overlaps):
    """Yield the largest affordable final cutoff for each effective initial cutoff."""
    modes = spectrum.initial_quanta.shape[1]
    if not modes:
        yield 0, 0
        return
    max_quanta, max_overlaps = int(max_quanta), int(max_overlaps)

    def largest_cutoff(limit, state_budget):
        lower, upper = 0, min(limit, state_budget - 1)
        while lower < upper:
            middle = (lower + upper + 1) // 2
            if _harmonic_state_count(modes, middle) <= state_budget:
                lower = middle
            else:
                upper = middle - 1
        return lower

    # Linear HT requires an extra initial layer at nonzero temperature.
    ht_layer = int(temperature > 0 and spectrum.condon_transition_dipole_au is not None)
    initial_limit = 0
    if temperature > 0:
        initial_limit = largest_cutoff(max_quanta + ht_layer, max_overlaps) - ht_layer
    for initial in range(initial_limit + 1):
        initial_count = _harmonic_state_count(modes, initial + ht_layer)
        yield initial, largest_cutoff(max_quanta, max_overlaps // initial_count)


def _adaptive_spectrum(
    solver, *, process: str, temperature: float, coverage: float,
    max_quanta: int, max_overlaps: int, qualify_photon_moments: bool = True,
) -> tuple[HarmonicSpectrum, list[dict]]:
    initial = 0
    final = min(2, max_quanta)
    attempts = []
    partial_spectra = {}
    retained_basis = None
    best_coverage = -np.inf
    insufficient_initial = -1
    tried = set()
    fallback = None
    overlap_error = None
    target_percent = f"{Decimal(str(float(coverage))):%}"

    def incomplete(message, /, **details):
        return WorkflowIncomplete(message, {
            **details, "process": process, "target_coverage": coverage, "basis_attempts": attempts,
            "retained_basis": retained_basis,
        }, partial_spectra)

    while True:
        if fallback is not None:
            basis = next(fallback, None)
            if basis is None:
                break
            initial, final = basis
        basis = initial, final
        spectrum = None
        # Greedy regrowth can reach a cutoff rejected during startup backoff.
        if basis not in tried:
            tried.add(basis)
            report_progress(f"{process.capitalize()} basis  |  initial quanta {initial}  |  final quanta {final}",
                            level=2)
            try:
                spectrum = solver(
                    process=process, temperature_kelvin=temperature,
                    initial_max_quanta=initial, final_max_quanta=final, max_overlaps=max_overlaps,
                )
            except WorkflowIncomplete as error:
                raise incomplete(str(error), **error.diagnostics) from error
            except ValueError as error:
                if "max_overlaps" not in str(error):
                    raise
                overlap_error = error
        if spectrum is None:
            if not attempts and final > 0:
                final -= 1
                continue
            if fallback is None and qualify_photon_moments and isinstance(partial_spectra.get(process), HarmonicSpectrum):
                # Final-state coverage improves within a row, and changing its
                # final cutoff cannot improve the initial thermal population.
                frontier = _affordable_harmonic_bases(partial_spectra[process], temperature, max_quanta, max_overlaps)
                nearest = sorted(frontier, key=lambda pair: (abs(pair[0] - initial), -pair[0]))
                fallback = (pair for pair in nearest if pair not in tried and pair[0] > insufficient_initial)
            if fallback is None:
                break
            continue
        population = spectrum.initial_population_coverage
        strength = spectrum.final_dipole_strength_coverage
        moments = getattr(spectrum, "positive_photon_moments", None) if qualify_photon_moments else None
        moment_report = photon_moment_report(moments, process, coverage)
        population_finite = isfinite(population)
        strength_finite = strength is None or isfinite(strength)
        attempt = {
            "initial_max_quanta": initial, "final_max_quanta": final,
            "initial_population_coverage": population if population_finite else None,
            "final_dipole_strength_coverage": strength if strength_finite else None,
            "positive_photon_moments": moment_report,
        }
        attempts.append(attempt)
        if not population_finite or not strength_finite:
            raise incomplete(f"{process} has nonfinite coverage")
        # A trade between cutoffs can reduce coverage. Keep the partial result
        # whose weakest required coverage is closest to the target.
        coverage_floor = min(
            population, 1.0 if strength is None else strength,
            *(entry.get("coverage_lower_bound", 0.0) for entry in moment_report.values()),
        )
        report_progress(f"{process.capitalize()} coverage floor {coverage_floor:.6%}  |  target {target_percent}",
                        level=2)
        if not qualify_photon_moments or coverage_floor >= best_coverage:
            best_coverage = coverage_floor
            partial_spectra[process] = spectrum
            retained_basis = attempt
        if qualify_photon_moments and any(entry["status"] == "unassessed" for entry in moment_report.values()):
            raise incomplete(f"{process} could not bound the omitted positive-photon moments")
        incomplete_moments = [entry for entry in moment_report.values() if entry["status"] == "incomplete"]
        strength_converged = strength is None or strength >= coverage
        if population >= coverage and strength_converged and not incomplete_moments:
            return spectrum, attempts
        if population < coverage:
            insufficient_initial = max(insufficient_initial, initial)
        if fallback is not None:
            continue
        if population < coverage and initial < max_quanta:
            initial += 1
            continue
        if population >= coverage:
            initial_deficit = final_deficit = 0.0
            for entry in incomplete_moments:
                initial_bound = entry["omitted_initial_upper_bound"]
                final_bound = entry["omitted_final_upper_bound"]
                total_bound = entry["retained"] + initial_bound + final_bound
                initial_deficit = max(initial_deficit, initial_bound / total_bound)
                final_deficit = max(final_deficit, final_bound / total_bound)
            can_grow_initial = initial < max_quanta and initial_deficit > 0
            can_grow_final = final < max_quanta and (final_deficit > 0 or not strength_converged)
            if can_grow_initial and (not can_grow_final or initial_deficit > final_deficit):
                initial += 1
                continue
            if can_grow_final:
                final += 1
                continue
        raise incomplete(
            f"{process} reached the vibrational ceiling before obtaining {target_percent} coverage",
            max_quanta=max_quanta,
        )
    raise incomplete(
        f"{process} exhausted the harmonic overlap budget before reaching {target_percent} coverage",
        max_overlaps=max_overlaps,
    ) from overlap_error


_REFERENCE_PLAN_FILE = "reference-plan.npz"


class _ReferenceCheckpoint:
    """Keep geometry checkpoints and verified stability transitions local to one attempt."""

    def __init__(self, folder, identity, *, resume, attempts):
        from .cpu_workflow import _write_checkpoint

        self.folder = folder
        self.path = folder / _REFERENCE_PLAN_FILE
        self.functionals = identity["functionals"]
        self.stability = identity["settings"]["stability_checks"]
        self.identity = _checkpoint_json(identity)
        self.index = 0
        self.history = []
        self.resume = resume
        if (folder / "configuration.npz").exists():
            raise ValueError("optimization_checkpoint belongs to a run with a single functional")
        if resume:
            try:
                with np.load(self.path, allow_pickle=False) as data:
                    if set(data.files) != {"configuration", "history"} or any(
                        data[name].shape != () or data[name].dtype.kind != "U" for name in data.files
                    ):
                        raise ValueError("unexpected reference checkpoint fields")
                    configuration = data["configuration"].item()
                    saved_identity = json.loads(configuration)
                    if not isinstance(saved_identity, dict):
                        raise ValueError("invalid reference checkpoint configuration")
                    if saved_identity.get("runtime") != identity["runtime"]:
                        raise ValueError("checkpoint uses a different numerical runtime")
                    if configuration != self.identity:
                        raise ValueError("checkpoint uses a different ordered functional plan or run configuration")
                    history = json.loads(data["history"].item())
                if not isinstance(history, list):
                    raise ValueError("invalid reference stability history")
                for record in history:
                    self._advance(record)
            except (ValueError, TypeError, OSError, EOFError, BadZipFile) as error:
                raise ValueError(f"invalid optimization reference plan {self.path}: {error}") from error
            attempts.extend(self.history)
        else:
            folder.mkdir(parents=True, exist_ok=True)
            try:
                _write_checkpoint(self.path, replace_existing=False, configuration=self.identity, history="[]")
            except FileExistsError as error:
                raise ValueError(f"optimization reference plan already exists at {self.path}; request resume") from error

    def _advance(self, record):
        if (not isinstance(record, dict)
                or record.get("xc") != self.functionals[self.index]
                or record.get("stability_checks") != self.stability
                or record.get("status") != "unstable"
                or not isinstance(record.get("reason"), str)
                or not isinstance(record.get("geometry_stage"), str)):
            raise ValueError("reference checkpoint contains an unexpected stability transition")
        channel = record.get("channel")
        if channel == "internal" and self.stability == "minima":
            self.stability = "all"
        elif channel == "restricted_to_unrestricted" and self.index + 1 < len(self.functionals):
            self.index += 1
            self.stability = "all"
        else:
            raise ValueError("reference checkpoint contains an unsupported stability transition")
        self.history.append(record)

    def save_transition(self, record):
        from .cpu_workflow import _write_checkpoint

        self._advance(record)
        _write_checkpoint(self.path, configuration=self.identity, history=json.dumps(self.history, allow_nan=False))

    def optimizer_options(self, options, index):
        folder = self.folder / f"reference-{index + 1:02d}"
        return {
            **options, "optimization_checkpoint": folder,
            "resume_optimization": self.resume and (folder / "configuration.npz").exists(),
        }


def _prepare_reference(
    prepare, settings: Settings, functionals: Sequence[str], attempts: list[dict], progress,
    optimizer_options, checkpoint: _ReferenceCheckpoint | None = None,
):
    """Restart preparation for an allowed stability recovery on one Hamiltonian at a time."""
    start = 0 if checkpoint is None else checkpoint.index
    for index in range(start, len(functionals)):
        xc = functionals[index]
        stability = settings.stability_checks if index == 0 else "all"
        options = optimizer_options
        if checkpoint is not None:
            stability = checkpoint.stability
            options = checkpoint.optimizer_options(optimizer_options, index)
        candidate = replace(settings, xc=xc, stability_checks=stability)
        while True:
            try:
                result = prepare(candidate, options)
            except UnstableReferenceError as error:
                attempts.append({
                    "xc": xc, "stability_checks": candidate.stability_checks, "status": "unstable",
                    "channel": error.channel, "geometry_stage": error.stage, "reason": str(error),
                })
                if error.channel == "internal" and candidate.stability_checks == "minima":
                    if checkpoint is not None:
                        checkpoint.save_transition(attempts[-1])
                    if progress is not None:
                        progress(f"Restarting {xc} with restricted orbital-stability recovery at each point")
                    candidate = replace(candidate, stability_checks="all")
                    continue
                if error.channel == "restricted_to_unrestricted" and index + 1 < len(functionals):
                    if checkpoint is not None:
                        checkpoint.save_transition(attempts[-1])
                    if progress is not None:
                        progress(f"Restarting the electronic workflow with alternate XC {functionals[index + 1]}")
                    break
                raise
            except ReferenceStabilityUnresolvedError as error:
                attempts.append({
                    "xc": xc, "stability_checks": candidate.stability_checks, "status": "stability_unresolved",
                    "channel": error.channel, "geometry_stage": error.stage, "reason": str(error),
                })
                raise
            except WorkflowIncomplete:
                attempts.append({
                    "xc": xc, "stability_checks": candidate.stability_checks, "status": "incomplete",
                })
                raise
            except (ElectronicConvergenceError, StateTrackingError) as error:
                attempts.append({
                    "xc": xc, "stability_checks": candidate.stability_checks, "status": "electronic_failure",
                    "failure_kind": "state_tracking" if isinstance(error, StateTrackingError) else "convergence",
                    "reason": str(error),
                })
                raise
            else:
                attempts.append({
                    "xc": xc, "stability_checks": candidate.stability_checks, "status": "prepared",
                })
                return result


def _validate_spectral_options(
    process, temperature_kelvin, coverage, max_quanta, max_overlaps, *,
    spectral_engine="sticks", sigma_cm_inverse=50.0, trace_relative_tolerance=1e-6, trace_step_cm_inverse=None,
):
    if process not in ("both", "absorption", "emission"):
        raise ValueError("process must be both, absorption or emission")
    if (isinstance(temperature_kelvin, bool) or not isinstance(temperature_kelvin, Real)
            or not isfinite(temperature_kelvin) or temperature_kelvin < 0):
        raise ValueError("temperature_kelvin must be nonnegative and finite")
    if spectral_engine not in ("sticks", "trace"):
        raise ValueError("spectral_engine must be sticks or trace")
    if spectral_engine == "trace":
        if (isinstance(sigma_cm_inverse, bool) or not isinstance(sigma_cm_inverse, Real)
                or not isfinite(sigma_cm_inverse) or sigma_cm_inverse < 0
                or not isfinite(sigma_cm_inverse * _GAUSSIAN_FWHM_PER_SIGMA)):
            raise ValueError("sigma_cm_inverse must be nonnegative and finite with a representable Gaussian width")
        if (isinstance(trace_relative_tolerance, bool) or not isinstance(trace_relative_tolerance, Real)
                or not 0 < trace_relative_tolerance < 1):
            raise ValueError("trace_relative_tolerance must be between zero and one")
        if trace_step_cm_inverse is not None:
            if (isinstance(trace_step_cm_inverse, bool) or not isinstance(trace_step_cm_inverse, Real)
                    or not 0 < trace_step_cm_inverse < sigma_cm_inverse / 2):
                raise ValueError("trace_step_cm_inverse must be positive and smaller than half the Gaussian sigma")
        return
    if trace_step_cm_inverse is not None or trace_relative_tolerance != 1e-6:
        raise ValueError("trace step and relative tolerance require spectral_engine='trace'")
    if isinstance(coverage, bool) or not isinstance(coverage, Real) or not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one")
    for name, value, minimum in (("max_quanta", max_quanta, 0), ("max_overlaps", max_overlaps, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


def run_prepared_ah(
    parameters: AdiabaticHessianParameters,
    transition_dipole_au: ArrayLike,
    *,
    electronic_method: str,
    dipole_derivatives_au: ArrayLike | None = None,
    emission_transition_dipole_au: ArrayLike | None = None,
    emission_dipole_derivatives_au: ArrayLike | None = None,
    process: Literal["both", "absorption", "emission"] = "both",
    temperature_kelvin: float = 0.0,
    coverage: float = 0.995,
    max_quanta: int = DEFAULT_MAX_QUANTA,
    max_overlaps: int = 250_000,
    spectral_engine: Literal["sticks", "trace"] = "sticks",
    sigma_cm_inverse: float = 50.0,
    trace_relative_tolerance: float = 1e-6,
    trace_step_cm_inverse: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> VibronicResult:
    """Run adaptive AH spectroscopy from explicitly prepared electronic data.

    Supply an AH model, normally built with `adiabatic_hessian`, and a
    length-gauge transition dipole at the ground minimum. Optional linear
    derivatives use its ground normal coordinates and the same phase. The
    optional emission expansion uses the excited origin and signed excited
    modes, with dipole components in the same ground Cartesian frame. The
    caller qualifies the electronic surfaces, derivatives and state identity.
    The default "sticks" engine uses adaptive vibrational cutoffs. The
    "trace" engine returns all-quanta moments and a Gaussian profile given
    by sigma_cm_inverse. Set sigma_cm_inverse to zero for moments alone.
    Coverage, max_quanta and max_overlaps apply only to sticks.
    Pass ``progress(message: str)`` to receive nuclear solver stage messages.
    """
    _validate_spectral_options(
        process, temperature_kelvin, coverage, max_quanta, max_overlaps,
        spectral_engine=spectral_engine, sigma_cm_inverse=sigma_cm_inverse,
        trace_relative_tolerance=trace_relative_tolerance, trace_step_cm_inverse=trace_step_cm_inverse,
    )
    if not isinstance(parameters, AdiabaticHessianParameters):
        raise ValueError("supply AdiabaticHessianParameters from the prepared electronic surfaces")
    if not isinstance(electronic_method, str) or not electronic_method.strip():
        raise ValueError("electronic_method must identify the method used to prepare both surfaces")
    emission_expansion = None
    emission_options = {}
    if emission_transition_dipole_au is not None:
        emission_transition_dipole_au = _as_real_array(emission_transition_dipole_au, (3,), "emission transition dipole")
        if emission_dipole_derivatives_au is not None:
            emission_dipole_derivatives_au = _as_real_array(
                emission_dipole_derivatives_au, (parameters.excited_frequencies_hartree.size, 3),
                "excited normal-mode dipole derivatives",
            )
        emission_expansion = (emission_transition_dipole_au, emission_dipole_derivatives_au)
        emission_options = {
            "emission_transition_dipole_au": emission_transition_dipole_au,
            "emission_dipole_derivatives_au": emission_dipole_derivatives_au,
        }
    elif emission_dipole_derivatives_au is not None:
        raise ValueError("emission dipole derivatives require an emission transition dipole")

    def solver(**options):
        return parameters.spectrum(
            transition_dipole_au=transition_dipole_au, dipole_derivatives_au=dipole_derivatives_au,
            **emission_options, **options,
        )

    absorption_ht = dipole_derivatives_au is not None
    emission_ht = absorption_ht if emission_expansion is None else emission_dipole_derivatives_au is not None
    uses_ht = (process != "emission" and absorption_ht) or (process != "absorption" and emission_ht)
    diagnostics = {
        "electronic_method": electronic_method.strip(),
        "electronic_validation": "caller_supplied",
        "temperature_kelvin": float(temperature_kelvin),
        "harmonic_gap_00_hartree": parameters.gap_00_hartree,
        "harmonic_reference": harmonic_model_properties(
            parameters, dipole_derivatives_au=dipole_derivatives_au,
            transition_dipole_at_ground_au=transition_dipole_au,
            emission_expansion=emission_expansion,
        ),
        "vibronic_terms": {"duschinsky": True, "herzberg_teller": uses_ht},
    }
    if emission_expansion is not None:
        diagnostics["vibronic_terms"]["herzberg_teller_by_process"] = {
            "absorption": absorption_ht, "emission": emission_ht,
        }
    used = "ah_ht" if uses_ht else "ah_fc"
    if spectral_engine == "trace":
        def direction_inputs(direction):
            return parameters._direction_inputs(
                process=direction, transition_dipole_au=transition_dipole_au, dipole_derivatives_au=dipole_derivatives_au,
                **emission_options,
            )

        return _solve_trace(
            direction_inputs, "ah", used, diagnostics, process=process, temperature_kelvin=temperature_kelvin,
            sigma_cm_inverse=sigma_cm_inverse, trace_relative_tolerance=trace_relative_tolerance,
            trace_step_cm_inverse=trace_step_cm_inverse, progress=progress,
        )
    return _qualify_spectra(
        solver, "ah", used, diagnostics, process=process, temperature_kelvin=temperature_kelvin,
        coverage=coverage, max_quanta=max_quanta, max_overlaps=max_overlaps, progress=progress,
    )


def run_vibronic(
    symbols: tuple[str, ...],
    coordinates_bohr: ArrayLike,
    settings: Settings | None = None,
    *,
    target_index: int = 0,
    masses_amu: ArrayLike | None = None,
    model: Literal["auto", "ah", "vg"] = "auto",
    backend: Literal["cpu", "gpu"] = "cpu",
    solvent: str | None = None,
    process: Literal["both", "absorption", "emission"] = "both",
    temperature_kelvin: float = 0.0,
    coverage: float = 0.995,
    max_quanta: int = DEFAULT_MAX_QUANTA,
    max_overlaps: int = 250_000,
    spectral_engine: Literal["sticks", "trace"] = "sticks",
    sigma_cm_inverse: float = 50.0,
    trace_relative_tolerance: float = 1e-6,
    trace_step_cm_inverse: float | None = None,
    fallback_xc: Sequence[str] = (),
    harmonic_archive: str | PathLike | None = None,
    optimizer: Literal["auto", "geometric", "cartesian"] = "auto",
    optimization_checkpoint: str | PathLike | None = None,
    resume_optimization: bool = False,
    root_following: Literal["isolated", "character"] = "isolated",
    progress: Callable[[str], None] | None = None,
) -> VibronicResult:
    """Predict singlet absorption and/or relaxed-state emission from one geometry.

    Coordinates are Cartesian bohr in atom order. Supply ``masses_amu`` to
    override PySCF's isotope-averaged atomic masses in the same order.
    The zero-based target labels
    the root at the relaxed ground geometry. The default requests adiabatic
    Hessians, Duschinsky rotation and Herzberg–Teller amplitudes, then screens
    direct electronic cuts for anharmonic effects. A requested model that
    cannot be qualified raises WorkflowIncomplete with available diagnostics.
    ``model="ah"`` requests the harmonic calculation directly and ``model="vg"``
    explicitly requests the vertical-gradient approximation.
    For a harmonic model, spectral_engine="trace" bypasses the stick basis
    and evaluates all-quanta moments plus a profile of width sigma_cm_inverse
    (zero requests moments only). A corrected automatic model uses the stick
    engine and requires a separate request if the trace was selected.
    The GPU backend uses analytic DF LR-TDA derivatives. Its optional solvent
    name selects equilibrium C-PCM. An unsupported analytic response fails
    with the reason recorded in the run error.
    An internal orbital instability can retry the same restricted model.
    Supply ordered ``fallback_xc`` alternatives to permit a fresh electronic
    preparation after a restricted-to-unrestricted instability. The target
    index is defined at the ground minimum of each attempted functional.
    Supply ``harmonic_archive`` to save the prepared harmonic reference before
    anharmonic screening or spectral convergence. Replay uses its saved
    electronic model with the requested nuclear settings.
    Pass ``progress(message: str)`` to receive workflow stage messages, including
    reference retries and spectral qualification. CLI verbosity is a separate
    presentation setting.
    """
    from .pyscf_adapter import _validated_masses

    if model not in ("auto", "ah", "vg"):
        raise ValueError("model must be auto, ah or vg")
    if backend not in ("cpu", "gpu"):
        raise ValueError("backend must be cpu or gpu")
    if solvent is not None and (not isinstance(solvent, str) or not solvent.strip() or backend != "gpu"):
        raise ValueError("a named equilibrium C-PCM solvent requires backend='gpu'")
    if harmonic_archive is not None:
        harmonic_archive = Path(harmonic_archive)
        if not harmonic_archive.parent.is_dir() or harmonic_archive.is_dir():
            raise ValueError("harmonic_archive must name a file in an existing directory")
    _validate_spectral_options(
        process, temperature_kelvin, coverage, max_quanta, max_overlaps,
        spectral_engine=spectral_engine, sigma_cm_inverse=sigma_cm_inverse,
        trace_relative_tolerance=trace_relative_tolerance, trace_step_cm_inverse=trace_step_cm_inverse,
    )
    if isinstance(target_index, bool) or not isinstance(target_index, Integral) or target_index < 0:
        raise ValueError("target_index must be an integer >= 0")
    if isinstance(symbols, str):
        raise ValueError("provide one element symbol per atom")
    symbols = tuple(symbols)
    geometry = np.asarray(coordinates_bohr, dtype=float)
    if len(symbols) < 2 or geometry.shape != (len(symbols), 3) or not np.isfinite(geometry).all():
        raise ValueError("provide at least two atoms and one finite Cartesian point per atom")
    if masses_amu is not None:
        masses_amu = _validated_masses(masses_amu, len(symbols)).copy()
    if settings is None:
        settings = replace(DEFAULT_SETTINGS, nstates=max(DEFAULT_SETTINGS.nstates, target_index + 2))
    elif not isinstance(settings, Settings):
        raise ValueError("settings must be a pyscf_esd.cpu.Settings instance")
    if isinstance(fallback_xc, str):
        raise ValueError("fallback_xc must be a sequence of XC names")
    fallback_xc = tuple(fallback_xc)
    if any(not isinstance(xc, str) or not xc.strip() for xc in fallback_xc):
        raise ValueError("fallback_xc must contain nonempty XC names")
    if optimizer not in ("auto", "geometric", "cartesian"):
        raise ValueError("optimizer must be auto, geometric or cartesian")
    if root_following not in ("isolated", "character"):
        raise ValueError("root_following must be isolated or character")
    if model == "vg" and root_following != "isolated":
        raise ValueError("root_following requires excited-state optimization (ah or auto)")
    if not isinstance(resume_optimization, (bool, np.bool_)):
        raise ValueError("resume_optimization must be a boolean")
    if resume_optimization and optimization_checkpoint is None:
        raise ValueError("resume_optimization requires optimization_checkpoint")
    functionals = tuple(dict.fromkeys((settings.xc, *fallback_xc)))
    checkpoint = None
    if optimization_checkpoint is not None:
        checkpoint = Path(optimization_checkpoint).resolve()
        if (checkpoint.exists() or resume_optimization) and not checkpoint.is_dir():
            raise ValueError("optimization_checkpoint must name a directory")
        if harmonic_archive is not None:
            archive = harmonic_archive.resolve()
            if archive.is_relative_to(checkpoint) or checkpoint.is_relative_to(archive):
                raise ValueError("optimization_checkpoint must be separate from harmonic_archive")
        if len(functionals) == 1 and (checkpoint / _REFERENCE_PLAN_FILE).exists():
            raise ValueError("optimization_checkpoint requires the original ordered fallback_xc plan")
    if model == "vg" and target_index >= settings.nstates:
        raise ValueError("target_index must name a requested root")

    optimizer_options = {}
    if optimizer != "auto" or optimization_checkpoint is not None:
        optimizer_options = dict(
            optimizer=optimizer, optimization_checkpoint=optimization_checkpoint, resume_optimization=resume_optimization,
        )
    if root_following != "isolated":
        optimizer_options["root_following"] = root_following
    trace_options = None if spectral_engine == "sticks" else dict(
        sigma_cm_inverse=sigma_cm_inverse, trace_relative_tolerance=trace_relative_tolerance,
        trace_step_cm_inverse=trace_step_cm_inverse,
    )
    requested = asdict(settings)
    attempts = []
    reference_checkpoint = None
    if checkpoint is not None and len(functionals) > 1:
        selected_optimizer, _ = select_optimizer(optimizer, geometry)
        reference_checkpoint = _ReferenceCheckpoint(
            checkpoint, {
                "schema_version": 1, "functionals": list(functionals), "settings": requested,
                "symbols": list(symbols), "coordinates_bohr": geometry.tolist(),
                "masses_amu": None if masses_amu is None else masses_amu.tolist(),
                "backend": backend, "solvent": solvent, "model": model, "target_index": int(target_index),
                "optimizer": optimizer, "selected_optimizer": selected_optimizer, "root_following": root_following,
                "runtime": _checkpoint_runtime(backend, selected_optimizer),
            },
            resume=bool(resume_optimization), attempts=attempts,
        )
    try:
        result = _prepare_reference(
            lambda candidate, candidate_optimizer_options: _run_vibronic_model(
                symbols, geometry, candidate, target_index=target_index, model=model, backend=backend,
                solvent=solvent, process=process, masses_amu=masses_amu,
                temperature_kelvin=temperature_kelvin, coverage=coverage, max_quanta=max_quanta,
                max_overlaps=max_overlaps, progress=progress, harmonic_archive=harmonic_archive,
                settings_requested=requested, reference_attempts=attempts, trace_options=trace_options,
                optimizer_options=candidate_optimizer_options,
            ),
            settings, functionals, attempts, progress, optimizer_options, reference_checkpoint,
        )
    except WorkflowIncomplete as error:
        error.diagnostics.update(settings_requested=requested, reference_attempts=attempts,
                                 electronic_backend=backend, solvent=solvent, spectral_engine=spectral_engine)
        raise
    except (ElectronicConvergenceError, StateTrackingError) as error:
        stage = "electronic_vg" if model == "vg" else "electronic_ah"
        raise WorkflowIncomplete(str(error), {
            "settings_requested": requested, "reference_attempts": attempts, "stage": stage,
            "electronic_backend": backend, "solvent": solvent, "spectral_engine": spectral_engine,
        }) from error
    result.diagnostics.update(settings_requested=requested, reference_attempts=attempts)
    return result


def _run_vibronic_model(
    symbols, geometry, settings, *, target_index, model, backend, solvent, process, temperature_kelvin,
    coverage, max_quanta, max_overlaps, progress, masses_amu, harmonic_archive, settings_requested, reference_attempts,
    trace_options, optimizer_options,
) -> VibronicResult:
    from .electronic_workflow import prepare_electronic

    density = "density fitted" if backend == "gpu" else "direct"
    method = f"Restricted {settings.xc}/{settings.basis}, singlet LR-TDA, {density}"
    if solvent is not None:
        method += f", equilibrium C-PCM ({solvent})"
    diagnostics = {
        "settings": asdict(settings), "reference_target_index": int(target_index),
        "electronic_backend": backend, "solvent": solvent,
        "electronic_method": method, "electronic_validation": "workflow_prepared",
        "atom_symbols": list(symbols),
        "temperature_kelvin": float(temperature_kelvin),
    }
    mass_options = {}
    if masses_amu is not None:
        diagnostics["atom_masses_amu"] = masses_amu.tolist()
        mass_options["masses_amu"] = masses_amu
    if model == "vg":
        if progress is not None:
            progress("Optimizing S0 and evaluating the vertical-gradient model")
        if backend == "gpu":
            from .gpu_adiabatic import prepare_gpu_vg

            ground, vg = prepare_gpu_vg(
                symbols, geometry, settings, target_index=target_index, solvent=solvent,
                **mass_options, **optimizer_options,
            )
        else:
            from .cpu_workflow import prepare_cpu_vg

            ground, vg = prepare_cpu_vg(
                symbols, geometry, settings, target_index=target_index, **mass_options, **optimizer_options,
            )
            diagnostics["ground_hessian_asymmetry_hartree_per_bohr2"] = vg.ground_hessian_asymmetry_hartree_per_bohr2
        diagnostics["ground_coordinates_bohr"] = np.asarray(ground).tolist()
        if vg.masses_amu is not None:
            diagnostics["atom_masses_amu"] = np.asarray(vg.masses_amu).tolist()
        diagnostics["gap_00_hartree"] = vg.model.gap_00_hartree
        diagnostics["harmonic_reference"] = harmonic_model_properties(
            vg.model, transition_dipole_at_ground_au=vg.model.transition_dipole_au,
        )
        parameters = _vg_as_ah(vg.model)
        derivatives = getattr(vg, "normal_dipole_derivatives_au", None)
        dipole_options = dict(
            transition_dipole_au=vg.model.transition_dipole_au,
            dipole_derivatives_au=derivatives,
        )
        diagnostics["vibronic_terms"] = {"duschinsky": False, "herzberg_teller": derivatives is not None}
        solver = vg.spectrum
        used = "vg"
        center = vg.center
        diagnostics["electronic"] = {
            **_pcm_settings(center),
            "representation": "vertical_gradient_equal_curvature_displaced_excited_surface",
            "electronic_states": {
                "at_ground_minimum": {
                    **_singlet_root_properties(center, vg.target_index, vg.model.transition_dipole_au),
                    "ground_state_gradient_hartree_per_bohr": np.asarray(vg.ground_gradient_hartree_per_bohr).tolist(),
                    "target_state_gradient_hartree_per_bohr": np.asarray(vg.excited_gradient_hartree_per_bohr).tolist(),
                },
            },
            "center_root_index": int(vg.target_index),
            "center_scf_residual_hartree": center.scf_residual,
            "center_scf_attempts": [asdict(attempt) for attempt in center.attempts],
            "center_tda_residuals_hartree": np.asarray(center.tda_residuals).tolist(),
            "center_tda_route": center.tda_route,
            "center_ground_gradient_max_hartree_per_bohr": float(np.max(np.abs(vg.ground_gradient_hartree_per_bohr))),
            "center_ground_energy_hartree": center.ground_energy_hartree,
            "vertical_excitation_hartree": float(center.excitation_energies_hartree[vg.target_index]),
            "reorganization_energy_hartree": vg.model.reorganization_energy_hartree,
            "excited_gradient_quadrature_grid_response": getattr(center, "excited_grid_response", False),
            "ground_hessian_quadrature_grid_response": getattr(center, "hessian_grid_response", False),
        }
        if getattr(vg, "ground_optimization", None) is not None:
            diagnostics["electronic"]["ground_optimization"] = vg.ground_optimization
        if harmonic_archive is not None:
            _save_workflow_model(
                harmonic_archive, parameters, vg.model.transition_dipole_au, derivatives,
                diagnostics, model, vg.masses_amu, center.settings, settings_requested, reference_attempts,
            )
    else:
        if progress is not None:
            progress("Optimizing S0 and the tracked singlet and checking electronic derivatives")
        direct_dipole = model == "auto" and len(symbols) == 2
        if backend == "gpu":
            from .gpu_adiabatic import prepare_gpu_electronic

            electronic = prepare_gpu_electronic(
                symbols, geometry, settings, target_index=target_index, direct_dipole=direct_dipole, solvent=solvent,
                **mass_options, **optimizer_options,
            )
        else:
            electronic = prepare_electronic(
                symbols, geometry, settings, target_index=target_index, direct_dipole=direct_dipole,
                **mass_options, **optimizer_options,
            )
        diagnostics.update(
            electronic=electronic.diagnostics,
            ground_coordinates_bohr=electronic.ground_coordinates_bohr.tolist(),
            excited_coordinates_bohr=electronic.excited_coordinates_bohr.tolist(),
            harmonic_gap_00_hartree=electronic.model.gap_00_hartree,
            vibronic_terms={"duschinsky": True, "herzberg_teller": electronic.dipole_derivatives_au is not None},
        )
        if electronic.masses_amu is not None:
            diagnostics["atom_masses_amu"] = np.asarray(electronic.masses_amu).tolist()

        parameters = electronic.model
        dipole_options = dict(
            transition_dipole_au=electronic.transition_dipole_au,
            dipole_derivatives_au=electronic.dipole_derivatives_au,
        )

        def ah_spectrum(**options):
            return parameters.spectrum(**dipole_options, **options)

        solver = ah_spectrum
        used = "ah_fc" if electronic.dipole_derivatives_au is None else "ah_ht"
        if harmonic_archive is not None:
            _save_workflow_model(
                harmonic_archive, electronic.model, electronic.transition_dipole_au, electronic.dipole_derivatives_au,
                diagnostics, model, electronic.masses_amu, electronic.settings or settings,
                settings_requested, reference_attempts, direct_excited_dipole=electronic.transition_dipole_at_excited_au,
            )
        if model == "auto":
            from .automatic_anharmonic import AnharmonicUnavailableError, prepare_anharmonic

            if progress is not None:
                progress("Screening direct electronic cuts for anharmonicity")
            try:
                anharmonic = prepare_anharmonic(electronic, progress=progress)
            except AnharmonicUnavailableError as error:
                raise WorkflowIncomplete(str(error), diagnostics) from error
            diagnostics["anharmonic"] = anharmonic.diagnostics
            status = anharmonic.diagnostics["status"]
            if status == "unsupported":
                reasons = " | ".join(anharmonic.diagnostics.get("reasons", ()))
                raise WorkflowIncomplete(
                    reasons or "the sampled potential exceeds the automatic anharmonic model",
                    diagnostics,
                )
            if status == "corrected":
                def solver(**options):
                    try:
                        return anharmonic.spectrum(**options)
                    except AnharmonicUnavailableError as error:
                        raise WorkflowIncomplete(str(error), {}) from error

                used = "anharmonic_ht"
                if anharmonic.diagnostics.get("solver") == "adaptive_open_dvr":
                    used = "anharmonic_direct_diatomic"
                    diagnostics["vibronic_terms"] = {
                        "common_diatomic_coordinate": True,
                        "dipole_model": "direct_coordinate_dependent",
                    }
            elif status != "harmonic_screened":
                raise RuntimeError(f"unknown anharmonic screening status {status!r}")

    if trace_options is not None:
        if used not in _HARMONIC_MODELS:
            diagnostics["model_used"] = used
            raise WorkflowIncomplete(
                "automatic screening selected an anharmonic model that requires the sticks engine", diagnostics,
            )
        return _solve_trace(
            lambda direction: parameters._direction_inputs(process=direction, **dipole_options),
            model, used, diagnostics, process=process, temperature_kelvin=temperature_kelvin,
            progress=progress, **trace_options,
        )
    return _qualify_spectra(
        solver, model, used, diagnostics, process=process, temperature_kelvin=temperature_kelvin,
        coverage=coverage, max_quanta=max_quanta, max_overlaps=max_overlaps, progress=progress,
    )


def _save_workflow_model(
    path, parameters, dipole, derivatives, diagnostics, requested_model, masses, settings, settings_requested,
    reference_attempts, *, direct_excited_dipole=None,
):
    source = {
        name: diagnostics[name] for name in (
            "electronic_backend", "solvent", "reference_target_index", "atom_symbols", "ground_coordinates_bohr",
            "excited_coordinates_bohr", "ground_hessian_asymmetry_hartree_per_bohr2",
        ) if name in diagnostics
    }
    source.update(
        settings=asdict(settings), settings_requested=settings_requested, spin=0, workflow_requested=requested_model,
        electronic_backend_distributions=_backend_versions(source["electronic_backend"]),
        reference_attempts=[*reference_attempts, {
            "xc": settings.xc, "stability_checks": settings.stability_checks, "status": "harmonic_prepared",
        }],
        dipole_model="condon_ground_minimum" if derivatives is None else "linear_herzberg_teller_ground_minimum",
    )
    if masses is not None:
        source["atom_masses_amu"] = masses
    qualification = dict(diagnostics["electronic"])
    qualification.pop("harmonic_reference", None)  # Derived from the numeric model during replay.
    source["electronic"] = qualification
    if direct_excited_dipole is not None:
        source["direct_transition_dipole_at_excited_au"] = direct_excited_dipole
    metadata = _model_metadata(
        diagnostics["electronic_method"], source_model="vg" if requested_model == "vg" else "ah",
        electronic_validation="workflow_prepared", source=source,
    )
    _write_harmonic_model(path, PreparedHarmonicModel(parameters, dipole, metadata, derivatives))
    diagnostics["harmonic_archive_path"] = str(path.resolve())


def _solve_trace(
    direction_inputs, model, used, diagnostics, *, process, temperature_kelvin, sigma_cm_inverse,
    trace_relative_tolerance, trace_step_cm_inverse, progress,
):
    profiles = {}
    moments = {}
    failures = {}
    spectral_status = {}
    trace_status = {}
    diagnostics.update(
        model_used=used, spectral_engine="trace", spectral_status=spectral_status, trace_status=trace_status,
        trace_settings={
            "relative_moment_tolerance": float(trace_relative_tolerance),
            "gaussian_sigma_cm_inverse": float(sigma_cm_inverse),
            "step_cm_inverse": None if trace_step_cm_inverse is None else float(trace_step_cm_inverse),
        },
    )
    for direction in ("absorption", "emission") if process == "both" else (process,):
        if progress is not None:
            progress(f"Evaluating the {direction} all-quanta harmonic trace")
        inputs = {**direction_inputs(direction), "temperature_kelvin": temperature_kelvin}
        record = {"profile_status": "not_requested"}
        try:
            trace = harmonic_trace_moments(**inputs, relative_tolerance=trace_relative_tolerance)
        except (ValueError, np.linalg.LinAlgError) as error:
            record.update(moment_status="unavailable", moment_reason=str(error))
        else:
            moments[direction] = trace
            if direction == "emission":
                observables = {
                    "M3": trace.population_weighted_einstein_a_s_inverse,
                    "M4": trace.population_weighted_radiant_power_w,
                }
            else:
                observables = {"M1": trace.population_weighted_oscillator_strength}
            missing = [order for order, value in observables.items() if value is None]
            record["moment_status"] = "qualified" if not missing else "incomplete"
            if missing:
                record["moment_reason"] = (
                    f"physical observables from {', '.join(missing)} could not be qualified "
                    "at the requested tolerance or converted to physical units"
                )
        if sigma_cm_inverse > 0:
            try:
                profiles[direction] = thermal_harmonic_spectrum(
                    **inputs, fwhm_cm_inverse=sigma_cm_inverse * _GAUSSIAN_FWHM_PER_SIGMA,
                    step_cm_inverse=trace_step_cm_inverse, include_radiant_power_density=direction == "emission",
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                record.update(profile_status="unavailable", profile_reason=str(error))
            else:
                record["profile_status"] = "available"
        trace_status[direction] = record
        report_progress(
            f"{direction.capitalize()} trace  |  moments {record['moment_status']}  |  "
            f"profile {record['profile_status'].replace('_', ' ')}", level=2,
        )
        reasons = [record[key] for key in ("moment_reason", "profile_reason") if key in record]
        spectral_status[direction] = "incomplete" if reasons else "complete"
        if reasons:
            failures[direction] = {"reason": " | ".join(reasons), **record}
    if failures:
        diagnostics["spectrum_failures"] = failures
        summary = " | ".join(f"{direction}: {error['reason']}" for direction, error in failures.items())
        raise WorkflowIncomplete(summary, diagnostics, partial_profiles=profiles, partial_moments=moments)
    return VibronicResult(model, used, {}, diagnostics, profiles=profiles, moments=moments)


def _qualify_spectra(
    solver, model, used, diagnostics, *, process, temperature_kelvin, coverage, max_quanta, max_overlaps, progress,
):
    spectra = {}
    origins = {}
    failures = {}
    spectral_status = {}
    diagnostics["model_used"] = used
    diagnostics["spectral_engine"] = "sticks"
    diagnostics["target_coverage"] = float(coverage)
    diagnostics["basis_attempts"] = {}
    diagnostics["retained_basis"] = {}
    for direction in ("absorption", "emission") if process == "both" else (process,):
        if progress is not None:
            progress(f"Converging the {direction} spectrum")
        try:
            spectrum, attempts = _adaptive_spectrum(
                solver, process=direction, temperature=temperature_kelvin, coverage=coverage,
                max_quanta=max_quanta, max_overlaps=max_overlaps, qualify_photon_moments=used in _HARMONIC_MODELS,
            )
        except WorkflowIncomplete as error:
            failures[direction] = {"reason": str(error), **error.diagnostics}
            spectral_status[direction] = "incomplete"
            attempts = error.diagnostics["basis_attempts"]
            spectrum = error.partial_spectra.get(direction)
            retained_basis = error.diagnostics["retained_basis"]
        else:
            spectral_status[direction] = "complete"
            retained_basis = attempts[-1]
        diagnostics["basis_attempts"][direction] = attempts
        if spectrum is None:
            continue
        spectra[direction] = spectrum
        diagnostics["retained_basis"][direction] = retained_basis
        zero_zero = (np.all(spectrum.initial_quanta == 0, axis=1)
                     & np.all(spectrum.final_quanta == 0, axis=1))
        if np.count_nonzero(zero_zero) == 1:
            origins[direction] = float(spectrum.photon_energy_hartree[zero_zero].item())
    diagnostics["predicted_00_lines_hartree"] = origins
    diagnostics["spectral_status"] = spectral_status
    if failures:
        diagnostics["spectrum_failures"] = failures
        summary = " | ".join(f"{direction} — {error['reason']}" for direction, error in failures.items())
        raise WorkflowIncomplete(summary, diagnostics, spectra)
    return VibronicResult(model, used, spectra, diagnostics)
