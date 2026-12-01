"""Replay a prepared harmonic internal-conversion channel."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .cli import _level, _package_version, _write_json
from ._output import Progress, add_verbosity_argument, using_progress
from .ic import ICBroadening, ICPreparation, load_ic_channel, run_prepared_ic
from .spectral_properties import HARTREE_TO_WAVENUMBER


def _diagnostic_lines(diagnostics):
    """Describe the diagnostics actually produced by this replay method."""
    lines = [
        f"Final vibrational states  {diagnostics['accepting_state_window']}",
        f"Relative convergence tolerance  {diagnostics['convergence_rtol']:.6g}",
        f"Absolute convergence tolerance  {diagnostics['convergence_atol_s_inverse']:.6g} s^-1",
    ]
    fields = (
        ("initial_max_quanta", "Initial total-quanta cutoff", ""),
        ("final_max_quanta", "Final total-quanta cutoff", ""),
        ("initial_level_count", "Retained initial levels", ""),
        ("final_level_count", "Retained final levels", ""),
        ("initial_population_coverage", "Retained initial population", ""),
        ("time_points", "Time-grid points", ""),
        ("time_step_inverse_cm", "Fine time-grid step", "cm"),
        ("time_window_inverse_cm", "Time-grid window", "cm"),
        ("omitted_rate_bound_s_inverse", "Omitted-strength rate bound", "s^-1"),
        ("step_halving_change_s_inverse", "Step-halving rate change", "s^-1"),
        ("window_doubling_change_s_inverse", "Window-doubling rate change", "s^-1"),
        ("incommensurate_grid_change_s_inverse", "Incommensurate-grid rate change", "s^-1"),
        ("analytic_time_tail_bound_s_inverse", "Analytic time-tail rate bound", "s^-1"),
        ("gaussian_tilt_inverse_cm", "Gaussian exponential tilt", "cm"),
        ("tilted_sampling_alias_bound_s_inverse", "Tilted sampling-alias rate bound", "s^-1"),
        ("tilted_roundoff_estimate_s_inverse", "Tilted roundoff rate estimate", "s^-1"),
    )
    for key, label, unit in fields:
        value = diagnostics.get(key)
        if value is not None:
            lines.append(f"{label}  {value:.8g}" + (f" {unit}" if unit else ""))
    if "sampling_guard_passed" in diagnostics:
        lines.append(f"Time-grid sampling guard passed  {diagnostics['sampling_guard_passed']}")
    if diagnostics.get("sampling_guard_passed") is False:
        lines.append("Time grid too coarse to resolve the vibrational energy range")
    if "time_points" in diagnostics:
        lines.append("Time-grid coordinates use inverse wavenumber (cm), with phase exp(-i t E_cm^-1).")
    return lines


def replay_ic(argv):
    """Replay prepared IC data and export the rate and numerical qualification.

    The result summary goes to stdout and timed progress goes to stderr.
    A computed rate that fails qualification is retained with exit code 2.
    """
    parser = argparse.ArgumentParser(prog="pyscf-esd ic", description=__doc__)
    parser.add_argument("channel", type=Path, metavar="CHANNEL.npz")
    parser.add_argument("--width", type=float, required=True, metavar="CM^-1",
                        help="Gaussian standard deviation or Lorentzian half width at half maximum")
    parser.add_argument("--kernel", choices=("gaussian", "lorentzian"), default="gaussian")
    preparation_group = parser.add_mutually_exclusive_group()
    preparation_group.add_argument("--temperature", type=float, metavar="K", help="initial Boltzmann temperature (default 0 K)")
    preparation_group.add_argument("--level", type=_level, action="append", metavar="N1,N2,...",
                                   help="initial vibrational level; repeat for an incoherent mixture")
    parser.add_argument("--weight", type=float, action="append", help="population for each --level in the same order")
    parser.add_argument("--method", choices=("correlation", "explicit"), default="correlation")
    parser.add_argument("--initial-max-quanta", type=int, help="initial thermal cutoff for explicit summation")
    parser.add_argument("--final-max-quanta", type=int, help="final cutoff for explicit summation")
    parser.add_argument("--max-overlaps", type=int, help="overlap budget for explicit summation")
    parser.add_argument("--output", type=Path, help="new output directory (default: archive name with .ic)")
    add_verbosity_argument(parser)
    args = parser.parse_args(argv)
    output = args.output or args.channel.with_suffix(".ic")
    if output.exists():
        parser.error(f"result destination already exists: {output}")
    if args.weight is not None and args.level is None:
        parser.error("--weight requires --level")
    options = {name: getattr(args, name) for name in ("initial_max_quanta", "final_max_quanta", "max_overlaps")
               if getattr(args, name) is not None}
    if args.method != "explicit" and options:
        parser.error("vibrational cutoff and overlap flags require --method explicit")

    progress = Progress(args.verbosity, "Internal conversion")
    try:
        progress(f"Reading prepared channel {args.channel}")
        channel = load_ic_channel(args.channel)
        progress(f"Loaded {channel.initial_state} -> {channel.final_state}; {len(channel.initial_frequencies_hartree)} modes", level=2)
        preparation = ICPreparation(
            temperature_kelvin=0.0 if args.temperature is None else args.temperature,
            initial_quanta=args.level, weights=args.weight,
        )
        broadening = ICBroadening(kind=args.kernel, width_cm_inverse=args.width)
        progress(f"Solving {channel.initial_state} -> {channel.final_state} with {args.method}")
        with using_progress(progress):
            result = run_prepared_ic(channel, preparation=preparation, broadening=broadening,
                                     method=args.method, **options)
        status = "complete" if result.converged else "incomplete"
        progress(f"Channel numerical qualification: {status}")
        progress(f"Qualified channel: {status}; kIC={result.rate_s_inverse:.8g} s^-1", level=2)
        payload = {"schema_version": 1, "pyscf_esd_version": _package_version(), "status": status,
                   "input_archive": str(args.channel.resolve()), **result.to_dict()}
        width_label = "Gaussian sigma" if args.kernel == "gaussian" else "Lorentzian HWHM"
        prep_label = (f"Boltzmann, {preparation.temperature_kelvin:g} K" if args.level is None else
                      f"occupations and populations {list(zip(args.level, preparation.weights.tolist()))}")
        rate_label = "kIC" if result.converged else "Unconverged estimate of kIC"
        report = "\n".join([
            f"Internal conversion  {channel.initial_state} -> {channel.final_state}",
            "",
            "1. Rate summary",
            f"Numerical status  {status}",
            f"{rate_label}  {result.rate_s_inverse:.10g} s^-1",
            f"Numerical error estimate  {result.diagnostics['convergence_error_s_inverse']:.6g} s^-1",
            f"Convergence criterion met  {bool(result.converged)}",
            *(["Interpretation  Retained estimate; numerical convergence was not established."] if not result.converged else []),
            "",
            "2. Prepared model and assumptions",
            f"Input archive  {args.channel}",
            *([f"Prepared electronic data  {channel.source}"] if channel.source else []),
            f"Energy reference  {channel.energy_reference or 'not provided in archive'}",
            f"Vibrational modes  {len(channel.initial_frequencies_hartree)}",
            f"Initial preparation  {prep_label}",
            f"Resonance width  {args.width:g} cm^-1 ({width_label})",
            f"Nuclear method  {args.method}",
            "Model  Harmonic surfaces with Duschinsky rotation and displacement.",
            "Coupling  Constant derivative coupling at the initial minimum; mode amplitudes interfere coherently.",
            "Population  Initial vibrational levels are combined incoherently.",
            "Width dependence  The normalized resonance kernel enters the rate; its width is a model input.",
            f"Electronic minimum gap (final - initial)  {channel.electronic_gap_hartree * HARTREE_TO_WAVENUMBER:.8g} cm^-1",
            f"Zero-point correction (final - initial)  {channel.zero_point_correction_hartree * HARTREE_TO_WAVENUMBER:.8g} cm^-1",
            f"0-0 gap (final - initial)  {channel.gap_00_hartree * HARTREE_TO_WAVENUMBER:.8g} cm^-1",
            "",
            "3. Numerical qualification",
            *_diagnostic_lines(result.diagnostics),
            "Numerical errors describe the supplied harmonic model, not electronic-structure or linewidth uncertainty.",
            "",
            "4. Files and references",
            "report.txt  Human-readable rate and qualification report.",
            "rates.json  Full-precision rate, prepared-model metadata and numerical diagnostics.",
            "Harmonic radiationless rates: Peng et al., Chem. Phys. 370, 215–222 (2010).",
            "  https://doi.org/10.1016/j.chemphys.2010.03.004",
            "Prepared IC API: https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/docs/api-reference.md#prepared-internal-conversion",
            "Replay and width conventions: https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/docs/command-line.md#prepared-internal-conversion-rates",
            "",
        ])
        progress(f"Publishing IC report and rates to {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            staged = Path(staging) / "result"
            staged.mkdir()
            (staged / "report.txt").write_text(report, encoding="utf-8")
            _write_json(staged / "rates.json", payload)
            staged.rename(output)
        print(report, end="")
        print(f"IC report  {output / 'report.txt'}")
        progress.done("Completed" if result.converged else "Incomplete numerical result saved")
        return 0 if result.converged else 2
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"pyscf-esd ic: {error}", file=sys.stderr)
        return 2
