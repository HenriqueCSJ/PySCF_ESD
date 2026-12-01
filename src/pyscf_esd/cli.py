"""Predict spectra from XYZ input or replay prepared spectra, rates, and antenna models."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from math import isfinite
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ._output import Progress, add_verbosity_argument, using_progress
from .harmonic_archive import _installed_version, run_harmonic_archive
from .reporting import _json_value, format_physical_report
from .spectral_properties import HARTREE_TO_EV, HARTREE_TO_WAVENUMBER, _EINSTEIN_A_FACTOR, spectral_line_properties
from .vibronic_properties import condon_ht_line_strengths
from .workflow import (
    DEFAULT_MAX_QUANTA, DEFAULT_SETTINGS, _GAUSSIAN_FWHM_PER_SIGMA,
    VibronicResult, WorkflowIncomplete, _validate_spectral_options, run_vibronic,
)


_ANGSTROM_PER_BOHR = 0.529177210903
# Integral of an isotropic vacuum absorption cross section over wavenumber
# is pi * r_e * f, with r_e in cm (CODATA 2022). The molar scale is decadic.
_CROSS_SECTION_PER_F = np.pi * 2.8179403205e-13
_MOLAR_ABSORPTIVITY_PER_CROSS_SECTION = 6.02214076e23 / (1000 * np.log(10))


def _package_version():
    return _installed_version("pyscf-esd") or "source"


def read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Read one Angstrom XYZ geometry, preserving the supplied atom order."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 2:
        raise ValueError("XYZ requires an atom count and comment line")
    try:
        count = int(lines[0])
    except ValueError as error:
        raise ValueError("the first XYZ line must be an atom count") from error
    atom_lines = lines[2:count+2]
    if count < 2 or len(atom_lines) != count or any(line.strip() for line in lines[count+2:]):
        raise ValueError("XYZ must contain one complete geometry with at least two atoms")
    symbols, coordinates = [], []
    for index, line in enumerate(atom_lines, start=1):
        row = line.split()
        if len(row) != 4:
            raise ValueError(f"XYZ atom {index} must contain a symbol and three coordinates")
        symbols.append(row[0])
        try:
            point = [float(item) for item in row[1:]]
        except ValueError as error:
            raise ValueError(f"XYZ atom {index} has invalid coordinates") from error
        if not all(isfinite(value) for value in point):
            raise ValueError(f"XYZ atom {index} has nonfinite coordinates")
        coordinates.append(point)
    return tuple(symbols), np.asarray(coordinates) / _ANGSTROM_PER_BOHR


def _write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=_json_value) + "\n",
                    encoding="utf-8")


def _quanta_at(states, index: int) -> str:
    return "" if states is None else " ".join(map(str, states[index]))


def _write_sticks(path: Path, spectrum, process: str, *, quanta_are_dvr_levels: bool = False):
    energy = spectrum.photon_energy_hartree
    frequency = energy * HARTREE_TO_WAVENUMBER
    lines = spectral_line_properties(spectrum, process)
    weighted = lines.photon_weighted_strength
    first = getattr(spectrum, "initial_quanta", None)
    last = getattr(spectrum, "final_quanta", None)
    initial_level = getattr(spectrum, "initial_level", None)
    final_level = getattr(spectrum, "final_level", None)
    initial_spectators = getattr(spectrum, "initial_spectator_quanta", None)
    final_spectators = getattr(spectrum, "final_spectator_quanta", None)
    if quanta_are_dvr_levels:
        initial_level, final_level = first[:, 0], last[:, 0]
        first, last = None, None
    dipoles = getattr(spectrum, "transition_dipole_au", None)
    dipole_terms = condon_ht_line_strengths(spectrum)
    absolute_columns = {
        "oscillator_strength": lines.oscillator_strength,
        "population_weighted_oscillator_strength": lines.population_weighted_oscillator_strength,
        "vacuum_einstein_a_s^-1": lines.einstein_a_s_inverse,
        "population_weighted_vacuum_einstein_a_s^-1": lines.population_weighted_einstein_a_s_inverse,
        "population_weighted_vacuum_radiant_power_w": lines.population_weighted_radiant_power_w,
        "initial_dvr_level": initial_level,
        "final_dvr_level": final_level,
        "condon_strength_au2": dipole_terms.get("condon_strength_au2"),
        "ht_strength_au2": dipole_terms.get("ht_strength_au2"),
        "condon_ht_interference_au2": dipole_terms.get("condon_ht_interference_au2"),
    }
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "wavenumber_cm^-1", "energy_hartree", "population", "dipole_strength_au^2",
            "photon_weighted_strength_relative_units", "initial_assignment_quanta", "final_assignment_quanta",
            "transition_dipole_x_au", "transition_dipole_y_au", "transition_dipole_z_au",
            *absolute_columns, "initial_spectator_quanta", "final_spectator_quanta",
            "energy_eV", "vacuum_wavelength_nm",
        ))
        for index, (wn, er, population, strength, value) in enumerate(
            zip(frequency, energy, spectrum.population, spectrum.dipole_strength_au2, weighted, strict=True),
        ):
            writer.writerow((
                wn, er, population, strength, value,
                _quanta_at(first, index), _quanta_at(last, index),
                *(("", "", "") if dipoles is None else dipoles[index]),
                *("" if values is None else values[index] for values in absolute_columns.values()),
                _quanta_at(initial_spectators, index), _quanta_at(final_spectators, index),
                er * HARTREE_TO_EV, 1e7 / wn if wn >= 1e7 / np.finfo(float).max else "",
            ))
    return frequency, lines


def _peak_half_maximum(points, profile, maximum):
    """Width of the connected peak containing the sampled global maximum."""
    half = profile[maximum] / 2
    above = profile >= half
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    ends = np.flatnonzero(above & ~np.r_[above[1:], False])
    peak_region = np.searchsorted(ends, maximum)
    left, right = starts[peak_region], ends[peak_region]

    def crossing(i, j):
        return float(points[i] + (points[j] - points[i]) * (half - profile[i]) / (profile[j] - profile[i]))

    lower = crossing(left - 1, left) if left > 0 else None
    upper = crossing(right, right + 1) if right + 1 < len(points) else None
    return {"number_of_regions_at_half_maximum": len(starts), "lower_cm^-1": lower, "upper_cm^-1": upper,
            "width_cm^-1": upper - lower if upper is not None and lower is not None else None}


def _write_profile(path: Path, positions: np.ndarray, strengths: np.ndarray, sigma: float, *,
                   absolute_path=None, process=None, radiant_power=None) -> dict | None:
    supported = strengths > 0
    if not np.any(supported):
        return None
    positions, strengths = positions[supported], strengths[supported]
    lower = max(0.0, float(positions.min()) - 6 * sigma)
    upper = float(positions.max()) + 6 * sigma
    segments = (upper - lower) / (sigma / 5)
    if not isfinite(segments) or segments > 200_000:
        raise ValueError("profile grid is too large; increase --sigma or pass --sigma 0 for sticks only")
    points = np.linspace(lower, upper, int(np.ceil(segments)) + 1)
    profile = np.zeros_like(points)
    power_profile = None if radiant_power is None else np.zeros_like(points)
    power_weights = None if radiant_power is None else radiant_power[supported]
    normal = 1 / (np.sqrt(2 * np.pi) * sigma)
    start = np.searchsorted(points, positions - 6 * sigma)
    stop = np.searchsorted(points, positions + 6 * sigma, side="right")
    for i, (center, strength, lo, hi) in enumerate(zip(positions, strengths, start, stop, strict=True)):
        gaussian = normal * np.exp(-0.5 * ((points[lo:hi] - center) / sigma)**2)
        profile[lo:hi] += strength * gaussian
        if power_profile is not None:
            power_profile[lo:hi] += power_weights[i] * gaussian
    np.savetxt(path, np.column_stack((points, profile)), delimiter=",",
               header="wavenumber_cm^-1,photon_weighted_density_relative_units_per_cm^-1", comments="")
    result = _profile_peak_properties(points, profile, sigma)
    if absolute_path is not None:
        result.update(_write_absolute_profile(absolute_path, points, profile, process, power_profile))
    return result


def _profile_peak_properties(points, profile, sigma):
    maximum = int(np.argmax(profile))
    peak = float(points[maximum])
    spacing = float(points[1] - points[0]) if len(points) > 1 else None
    if 0 < maximum < len(points) - 1:
        left, center, right = profile[maximum - 1:maximum + 2]
        curvature = left - 2 * center + right
        if curvature < 0:
            peak += float(0.5 * (left - right) / curvature) * spacing
    return {
        "sampled_peak_cm^-1": float(points[maximum]),
        "local_quadratic_peak_cm^-1": peak,
        "grid_spacing_cm^-1": spacing,
        "sigma_cm^-1": sigma,
        "kernel_fwhm_cm^-1": _GAUSSIAN_FWHM_PER_SIGMA * sigma,
        "global_peak_half_maximum": _peak_half_maximum(points, profile, maximum),
        "peak_position_eV": float(peak * HARTREE_TO_EV / HARTREE_TO_WAVENUMBER),
        "peak_equivalent_vacuum_wavelength_nm": float(1e7 / peak) if peak > 0 else None,
    }


def _write_absolute_profile(path, points, profile, process, power_profile):
    result = {}
    if process == "absorption":
        density = (2 / 3) * profile
        cross_section = _CROSS_SECTION_PER_F * density
        epsilon = _MOLAR_ABSORPTIVITY_PER_CROSS_SECTION * cross_section
        columns = (points, density, cross_section, epsilon)
        header = ("wavenumber_cm^-1,oscillator_strength_density_per_cm^-1,"
                  "vacuum_absorption_cross_section_cm^2_per_molecule,"
                  "vacuum_decadic_molar_absorptivity_L_mol^-1_cm^-1")
        result["peak_vacuum_molar_absorptivity_L_mol^-1_cm^-1"] = float(epsilon.max())
        result["peak_vacuum_absorption_cross_section_cm^2_per_molecule"] = float(cross_section.max())
        result["absolute_intensity_convention"] = (
            "Isotropic electric dipole, vacuum optical prefactor, decadic Beer-Lambert scale. "
            "Peak heights refer to the sampled wavenumber grid and the chosen Gaussian width."
        )
    else:
        rate_density = _EINSTEIN_A_FACTOR * profile
        columns = (points, rate_density, power_profile)
        header = ("wavenumber_cm^-1,vacuum_photon_rate_density_s^-1_per_cm^-1,"
                  "vacuum_radiant_power_density_W_per_cm^-1")
        power_peak = int(np.argmax(power_profile))
        result["peak_vacuum_photon_rate_density_s^-1_per_cm^-1"] = float(rate_density.max())
        result["peak_vacuum_radiant_power_density_W_per_cm^-1"] = float(power_profile[power_peak])
        result["sampled_radiant_power_peak_cm^-1"] = float(points[power_peak]) if power_profile[power_peak] > 0 else None
        result["absolute_intensity_convention"] = (
            "Per molecule in the emitting electronic state, vacuum optical prefactor. "
            "Each line's photon energy is applied before broadening for the radiant-power profile."
        )
    np.savetxt(path, np.column_stack(columns), delimiter=",", header=header, comments="")
    return result


def _write_trace_profiles(directory, stem, profile, entry):
    points = profile.wavenumber_cm_inverse
    density = profile.photon_weighted_density_per_cm_inverse
    power = profile.vacuum_radiant_power_density_w_per_cm_inverse
    process = profile.process
    entry.update(profile=f"{stem}_profile.csv", absolute_profile=f"{stem}_absolute_profile.csv")
    np.savetxt(
        directory / entry["profile"], np.column_stack((points, density)), delimiter=",", comments="",
        header="wavenumber_cm^-1,photon_weighted_density_relative_units_per_cm^-1",
    )
    absolute = _write_absolute_profile(directory / entry["absolute_profile"], points, density, process, power)
    # The signed wavenumber grid preserves Gaussian tails across zero. Only
    # positive wavenumbers have a positive vacuum wavelength and a Jacobian.
    positive = np.flatnonzero(points >= 1e7 / np.finfo(float).max)[::-1]
    if len(positive):
        wavenumbers = points[positive]
        jacobian = (wavenumbers / 1e7) * wavenumbers
        columns = [1e7 / wavenumbers, density[positive] * jacobian]
        header = ["vacuum_wavelength_nm", "photon_weighted_density_relative_units_per_nm"]
        if process == "absorption":
            columns.append((2 / 3) * columns[1])
            header.append("oscillator_strength_density_per_nm")
        else:
            columns.extend((_EINSTEIN_A_FACTOR * columns[1], power[positive] * jacobian))
            header.extend(("vacuum_photon_rate_density_s^-1_per_nm", "vacuum_radiant_power_density_W_per_nm"))
        entry["wavelength_profile"] = f"{stem}_wavelength_profile.csv"
        np.savetxt(
            directory / entry["wavelength_profile"], np.column_stack(columns), delimiter=",",
            header=",".join(header), comments="",
        )
    if np.any(density > 0):
        sigma = profile.fwhm_cm_inverse / _GAUSSIAN_FWHM_PER_SIGMA
        return {**_profile_peak_properties(points, density, sigma), **absolute}
    return None


def _publish(output: Path, payload: dict, result: VibronicResult | None, sigma: float):
    """Write the spectrum reports, available CSV exports, and run diagnostics."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pyscf-esd-", dir=output.parent) as temporary:
        staged = Path(temporary)
        files = {}
        if result is None:
            diagnostics = payload["diagnostics"]
            result = VibronicResult(payload["model_requested"], diagnostics.get("model_used", "unavailable"),
                                    {}, diagnostics)
        properties = result.physical_properties
        properties["run_status"] = payload["status"]
        if "reason" in payload:
            properties["incomplete_reason"] = payload["reason"]
        if "scientific_use" in payload:
            properties["scientific_use"] = payload["scientific_use"]
        context = {
            "input_file": payload.get("input_xyz") or payload.get("input_harmonic_archive"),
            "elapsed_before_export_s": payload.get("elapsed_before_export_s"),
            "openmp_threads": payload.get("openmp_threads"),
            "version": payload.get("pyscf_esd_version"),
        }
        properties["run_context"] = {key: value for key, value in context.items() if value is not None}
        properties["run_diagnostics"] = "diagnostics.json"
        output_files = {"physical_report": "report.txt", "physical_properties": "properties.json",
                        "run_diagnostics": "diagnostics.json"}
        profiles = {}
        if result.diagnostics.get("spectral_engine") == "trace":
            for process, status in result.diagnostics.get("spectral_status", {}).items():
                entry = {"coverage_status": status, **result.diagnostics["trace_status"][process]}
                if process in result.profiles:
                    # The grid can qualify even when a trace moment is withheld.
                    peak = _write_trace_profiles(staged, process, result.profiles[process], entry)
                    for key in ("profile", "absolute_profile", "wavelength_profile"):
                        if key in entry:
                            output_files[f"{process}_{key}"] = entry[key]
                    if peak is not None:
                        profiles[process] = peak
                files[process] = entry
        for process, spectrum in result.spectra.items():
            status = result.diagnostics["spectral_status"][process]
            stem = process if status == "complete" else f"{process}_partial"
            filename = f"{stem}_sticks.csv"
            frequency, lines = _write_sticks(
                staged / filename, spectrum, process,
                quanta_are_dvr_levels=result.model_used == "anharmonic_direct_diatomic",
            )
            entry = {"sticks": filename, "count": len(frequency), "coverage_status": status}
            output_files[f"{process}_sticks"] = filename
            if sigma > 0:
                relative = f"{stem}_profile.csv"
                absolute = f"{stem}_absolute_profile.csv"
                profile = _write_profile(staged / relative, frequency, lines.photon_weighted_strength, sigma,
                                         absolute_path=staged / absolute, process=process,
                                         radiant_power=lines.population_weighted_radiant_power_w)
                if profile is not None:
                    entry.update(profile=relative, absolute_profile=absolute)
                    output_files[f"{process}_profile"] = relative
                    output_files[f"{process}_absolute_profile"] = absolute
                    profiles[process] = profile
            files[process] = entry
        if profiles:
            properties["gaussian_profiles"] = profiles
            if all(
                direction in profiles and (
                    files[direction].get("profile_status") == "available"
                    or files[direction]["coverage_status"] == "complete"
                )
                for direction in ("absorption", "emission")
            ):
                properties["gaussian_peak_stokes_shift_cm^-1"] = (
                    profiles["absorption"]["local_quadratic_peak_cm^-1"]
                    - profiles["emission"]["local_quadratic_peak_cm^-1"]
                )
                grid_spacing = max(profile["grid_spacing_cm^-1"] or 0 for profile in profiles.values())
                properties["gaussian_peak_difference_below_grid_spacing"] = (
                    abs(properties["gaussian_peak_stokes_shift_cm^-1"]) < grid_spacing
                )
        properties["output_files"] = output_files
        _write_json(staged / "properties.json", properties)
        (staged / "report.txt").write_text(format_physical_report(properties), encoding="utf-8")
        _write_json(staged / "diagnostics.json", {**payload, "spectra": files,
                                                  "physical_properties": "properties.json", "physical_report": "report.txt"})
        # Reserve the final directory without replacing an existing run. Write
        # diagnostics last so an interrupted publication has no success record.
        output.mkdir()
        for file in sorted(staged.iterdir(), key=lambda item: item.name == "diagnostics.json"):
            file.rename(output / file.name)
    return properties


def _print_properties(properties: dict | None) -> None:
    if properties is not None:
        print(format_physical_report(properties, detailed=False), end="")


def _level(value):
    try:
        numbers = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("supply comma-separated vibrational occupations") from error
    if min(numbers) < 0:
        raise argparse.ArgumentTypeError("vibrational occupations must be nonnegative")
    return numbers


def main(argv: list[str] | None = None) -> int:
    """Run a CLI workflow with progress on stderr and final output on stdout."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["ic"]:
        from .ic_cli import replay_ic

        return replay_ic(argv[1:])
    if argv[:1] == ["isc"]:
        from .isc_cli import replay_isc

        return replay_isc(argv[1:])
    if argv[:1] == ["antenna"]:
        from .antenna_cli import replay_antenna

        return replay_antenna(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Prepared workflows: pyscf-esd ic, isc, and antenna. See each command's --help.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_package_version()}")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("xyz", type=Path, nargs="?", help="single XYZ molecular geometry in Angstrom")
    inputs.add_argument("--replay", type=Path, metavar="NPZ", help="saved harmonic model for a nuclear-only run")
    parser.add_argument("--harmonic-archive", type=Path, metavar="NPZ",
                        help="save the harmonic model before screening or solving the spectrum")
    parser.add_argument("--output", type=Path, help="new result directory (default: input name with .esd)")
    parser.add_argument("--model", choices=("auto", "ah", "vg"),
                        help="automatic anharmonic screening, explicit harmonic AH, or explicit VG")
    parser.add_argument("--backend", choices=("cpu", "gpu"),
                        help="electronic backend (GPU uses analytic density-fitted derivatives)")
    parser.add_argument("--solvent", help="named equilibrium C-PCM solvent for --backend gpu")
    parser.add_argument("--process", choices=("both", "absorption", "emission"), default="both")
    parser.add_argument("--state", type=int, help="singlet root number at relaxed S0 (1 = S1)")
    parser.add_argument("--charge", type=int)
    parser.add_argument("--basis")
    parser.add_argument("--xc")
    parser.add_argument("--fallback-xc", action="append", metavar="XC",
                        help="ordered alternate functional after restricted-to-unrestricted instability")
    parser.add_argument("--reference-checks", choices=("minima", "all"),
                        help="check orbital stability at optimized minima or at every electronic point")
    parser.add_argument("--optimizer", choices=("auto", "geometric", "cartesian"),
                        help="geometry optimizer (default: auto)")
    parser.add_argument("--optimization-checkpoint", type=Path, metavar="DIRECTORY",
                        help="save geometry optimization checkpoints to a directory")
    parser.add_argument("--resume-optimization", action="store_true",
                        help="resume geometry optimization from the checkpoint directory")
    parser.add_argument("--root-following", choices=("isolated", "character"),
                        help="policy for tracking the excited state during optimization (default: isolated)")
    parser.add_argument("--temperature", type=float, default=0.0, metavar="K")
    parser.add_argument("--coverage", type=float, default=0.995, help="target nuclear coverage (default: 0.995)")
    parser.add_argument("--sigma", type=float, default=50.0, metavar="CM^-1",
                        help="Gaussian standard deviation (0 writes sticks or trace moments only)")
    parser.add_argument("--spectral-engine", choices=("sticks", "trace"), default="sticks",
                        help="adaptive assigned sticks or harmonic all-quanta profiles and moments")
    parser.add_argument("--trace-relative-tolerance", type=float,
                        help="relative tolerance for positive-photon trace moments (default: 1e-6)")
    parser.add_argument("--trace-step", type=float, metavar="CM^-1",
                        help="optional wavenumber spacing for the harmonic trace profile")
    parser.add_argument("--max-quanta", type=int, default=DEFAULT_MAX_QUANTA)
    parser.add_argument("--max-overlaps", type=int, default=250_000)
    add_verbosity_argument(parser)
    args = parser.parse_args(argv)
    input_path = args.replay if args.replay is not None else args.xyz
    output = args.output if args.output is not None else input_path.with_suffix(".esd")
    if output.exists():
        parser.error(f"result destination already exists: {output}")
    if not isfinite(args.sigma) or args.sigma < 0:
        parser.error("--sigma must be nonnegative and finite")
    if args.spectral_engine == "sticks" and (args.trace_relative_tolerance is not None or args.trace_step is not None):
        parser.error("--trace-relative-tolerance and --trace-step require --spectral-engine trace")
    trace_tolerance = 1e-6 if args.trace_relative_tolerance is None else args.trace_relative_tolerance
    try:
        _validate_spectral_options(
            args.process, args.temperature, args.coverage, args.max_quanta, args.max_overlaps,
            spectral_engine=args.spectral_engine, sigma_cm_inverse=args.sigma,
            trace_relative_tolerance=trace_tolerance, trace_step_cm_inverse=args.trace_step,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.replay is not None:
        electronic_options = (
            "model", "backend", "solvent", "state", "charge", "basis", "xc", "fallback_xc", "reference_checks",
            "harmonic_archive", "optimizer", "optimization_checkpoint", "root_following",
        )
        for name in electronic_options:
            if getattr(args, name) is not None:
                parser.error(f"--{name.replace('_', '-')} cannot be combined with --replay")
        if args.resume_optimization:
            parser.error("--resume-optimization cannot be combined with --replay")
    if args.harmonic_archive is not None:
        archive = args.harmonic_archive.resolve()
        destination = output.resolve()
        if archive == args.xyz.resolve() or archive.is_relative_to(destination) or destination.is_relative_to(archive):
            parser.error("--harmonic-archive must be separate from the XYZ input and result directory")
    if args.state is not None and args.state < 1:
        parser.error("--state must be at least 1")
    if args.solvent is not None and args.backend != "gpu":
        parser.error("--solvent requires --backend gpu")
    if args.model == "vg" and args.root_following is not None:
        parser.error("--root-following requires excited-state optimization with --model ah or auto")
    if args.resume_optimization and args.optimization_checkpoint is None:
        parser.error("--resume-optimization requires --optimization-checkpoint")
    if args.optimization_checkpoint is not None:
        checkpoint = args.optimization_checkpoint.resolve()
        if (checkpoint.exists() or args.resume_optimization) and not checkpoint.is_dir():
            parser.error("--optimization-checkpoint must name a directory")
        conflicts = [input_path.resolve(), output.resolve()]
        if args.harmonic_archive is not None:
            conflicts.append(args.harmonic_archive.resolve())
        if any(path.is_relative_to(checkpoint) or checkpoint.is_relative_to(path) for path in conflicts):
            parser.error("--optimization-checkpoint must be separate from the input, result and archive paths")

    progress = Progress(args.verbosity, "Vibronic spectra")
    progress(f"Input: {input_path.name}  |  {args.process}  |  {args.temperature:g} K")
    progress(f"Nuclear solver: {args.spectral_engine}  |  Gaussian σ: {args.sigma:g} cm^-1", level=2)
    payload = {"schema_version": 1, "pyscf_esd_version": _package_version(), "gaussian_sigma_cm^-1": args.sigma}
    nuclear_options = {
        "process": args.process, "temperature_kelvin": args.temperature, "coverage": args.coverage,
        "max_quanta": args.max_quanta, "max_overlaps": args.max_overlaps,
        # The workflow's public callback receives stage messages. Downstream
        # solver events use the CLI progress context for level filtering.
        "progress": progress if args.verbosity else None,
    }
    if args.spectral_engine == "trace":
        nuclear_options.update(
            spectral_engine="trace", sigma_cm_inverse=args.sigma,
            trace_relative_tolerance=trace_tolerance, trace_step_cm_inverse=args.trace_step,
        )
    optimization = {}
    for key in ("optimizer", "optimization_checkpoint", "root_following"):
        if getattr(args, key) is not None:
            optimization[key] = getattr(args, key)
    if args.resume_optimization:
        optimization["resume_optimization"] = True
    model = args.model or "auto"
    try:
        try:
            if args.replay is not None:
                payload["input_harmonic_archive"] = str(args.replay.resolve())
                progress("Loading prepared harmonic model")
                with using_progress(progress):
                    result = run_harmonic_archive(args.replay, **nuclear_options)
            else:
                payload["input_xyz"] = str(args.xyz.resolve())
                symbols, geometry = read_xyz(args.xyz)
                from pyscf import lib

                if not os.environ.get("OMP_NUM_THREADS"):
                    lib.num_threads(min(os.cpu_count() or 1, 4 if len(symbols) <= 12 else 8))
                root = args.state if args.state is not None else 1
                settings = replace(
                    DEFAULT_SETTINGS, basis=args.basis if args.basis is not None else DEFAULT_SETTINGS.basis,
                    xc=args.xc if args.xc is not None else DEFAULT_SETTINGS.xc,
                    charge=args.charge if args.charge is not None else DEFAULT_SETTINGS.charge,
                    nstates=max(DEFAULT_SETTINGS.nstates, root + 2),
                    stability_checks=args.reference_checks or DEFAULT_SETTINGS.stability_checks,
                )
                payload["openmp_threads"] = lib.num_threads()
                backend = args.backend or "cpu"
                medium = args.solvent or "vacuum"
                progress(
                    f"{len(symbols)} atoms  |  {settings.xc}/{settings.basis}  |  S{root} at S0  |  "
                    f"{backend.upper()}  |  {medium}  |  {model.upper()}"
                )
                progress(f"Charge: {settings.charge:+d}  |  OpenMP threads: {payload['openmp_threads']}",
                         level=2)
                with using_progress(progress):
                    result = run_vibronic(
                        symbols, geometry, settings, target_index=root - 1, model=model, backend=backend,
                        solvent=args.solvent, fallback_xc=args.fallback_xc or (), harmonic_archive=args.harmonic_archive,
                        **nuclear_options, **optimization,
                    )
        except WorkflowIncomplete as error:
            payload["elapsed_before_export_s"] = progress.elapsed
            progress("Writing available results and diagnostics")
            requested = error.diagnostics.get("harmonic_archive", {}).get("source_model", model)
            partial = None
            if error.partial_spectra or error.partial_profiles or error.partial_moments:
                partial = VibronicResult(requested, error.diagnostics["model_used"],
                                         error.partial_spectra, error.diagnostics,
                                         profiles=error.partial_profiles, moments=error.partial_moments)
            properties = _publish(output, {**payload, "status": "incomplete", "reason": str(error),
                                           "model_requested": requested, "diagnostics": error.diagnostics},
                                  partial, args.sigma)
            _print_properties(properties)
            print(f"pyscf-esd: {error}. Diagnostics: {output / 'diagnostics.json'}", file=sys.stderr)
            progress.done("Incomplete")
            return 2
        payload["elapsed_before_export_s"] = progress.elapsed
        progress("Writing spectrum data and physical report")
        properties = _publish(output, {**payload, "status": "complete", "model_requested": result.model_requested,
                                       "model_used": result.model_used,
                                       "diagnostics": result.diagnostics}, result, args.sigma)
        _print_properties(properties)
    except ImportError as error:
        print(f"pyscf-esd: {error}. Install with python -m pip install '.[workflow]' on Linux or WSL.",
              file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as error:
        print(f"pyscf-esd: {error}", file=sys.stderr)
        return 2
    progress.done()
    print(f"{result.model_used}: {output / 'report.txt'}")
    return 0
