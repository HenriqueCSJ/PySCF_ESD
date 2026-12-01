"""Replay prepared intersystem-crossing channels and report Golden Rule rates."""

from __future__ import annotations

import argparse
from math import fsum
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .cli import _level, _package_version, _write_json
from ._output import Progress, add_verbosity_argument, using_progress
from .coupling_samples import _canonical_state_label
from .isc import ISCBroadening, ISCPreparation, _validate_spin_labels, load_isc_channel, run_prepared_isc
from .spectral_properties import HARTREE_TO_WAVENUMBER


def _diagnostic_lines(diagnostics, weights):
    """Summarize existing term-by-spin diagnostics in the channel's rate convention."""
    lines = [
        f"Final vibrational states  {diagnostics['accepting_state_window']}",
        f"Relative convergence tolerance  {diagnostics['convergence_rtol']:.6g}",
        f"Absolute convergence tolerance  {diagnostics['convergence_atol_s_inverse']:.6g} s^-1",
    ]
    for key, label, unit in (
        ("initial_max_quanta", "Initial total-quanta cutoff", ""),
        ("final_max_quanta", "Final total-quanta cutoff", ""),
        ("initial_level_count", "Retained initial levels", ""),
        ("final_level_count", "Retained final levels", ""),
        ("initial_population_coverage", "Retained initial population", ""),
        ("time_points", "Time-grid points", ""),
        ("time_step_inverse_cm", "Fine time-grid step", "cm"),
        ("time_window_inverse_cm", "Time-grid window", "cm"),
    ):
        value = diagnostics.get(key)
        if value is not None:
            lines.append(f"{label}  {value:.8g}" + (f" {unit}" if unit else ""))
    for key, label in (
        ("omitted_rate_bound_s_inverse", "Omitted-strength rate bound"),
        ("step_halving_change_s_inverse", "Step-halving rate change"),
        ("window_doubling_change_s_inverse", "Window-doubling rate change"),
        ("incommensurate_grid_change_s_inverse", "Incommensurate-grid rate change"),
        ("analytic_time_tail_bound_s_inverse", "Analytic time-tail rate bound"),
    ):
        if diagnostics.get(key) is not None:
            components = np.asarray(diagnostics[key])[-1]
            value = components.sum() if weights is None else weights @ components
            lines.append(f"{label}  {value:.6g} s^-1")
    if "sampling_guard_passed" in diagnostics:
        lines.append(f"Time-grid sampling guard passed  {diagnostics['sampling_guard_passed']}")
    if diagnostics.get("sampling_guard_passed") is False:
        lines.append("Time grid too coarse to resolve the vibrational energy range")
    if "time_points" in diagnostics:
        lines.append("Time-grid coordinates use inverse wavenumber (cm), with phase exp(-i t E_cm^-1).")
    return lines


def _spin_preparation(channel):
    declared = channel.spin_preparation
    named = None
    if declared is not None:
        _validate_spin_labels(channel.initial_state, channel.final_state, declared)
    else:
        initial = _canonical_state_label(channel.initial_state)
        final = _canonical_state_label(channel.final_state)
        if initial is not None and final is not None:
            initial_spin, final_spin = initial[0], final[0]
            if initial_spin == final_spin:
                raise ValueError("ISC requires different initial and final spin manifolds")
            named = "initial_triplet" if initial_spin == "T" else "final_triplet"
    preparation = declared or named or "final_triplet"
    if len(channel.spin_basis) != 3:
        raise ValueError("ISC replay requires all three triplet spin components")
    if (channel.spin_weights is not None) != (preparation == "initial_triplet"):
        raise ValueError("initial triplet ISC requires explicit populations and final triplet ISC uses unit multiplicity")
    return preparation


def _check_channels(channels):
    first = channels[0]
    preparation = _spin_preparation(first)
    explicit_spin_labels = any(channel.spin_preparation is not None for channel in channels)
    final_states = set()
    for channel in channels:
        if _spin_preparation(channel) != preparation:
            raise ValueError("channels in one total must share the initial spin preparation")
        if channel.spin_basis != first.spin_basis:
            raise ValueError("channels in one total must share the ordered triplet spin basis")
        if preparation == "initial_triplet" and not np.allclose(
            channel.spin_weights, first.spin_weights, atol=1e-12, rtol=0,
        ):
            raise ValueError("channels in one total must share the initial triplet populations")
        initial = channel.initial_frequencies_hartree
        if (channel.initial_state != first.initial_state or channel.initial_mode_labels != first.initial_mode_labels
                or channel.energy_reference != first.energy_reference
                or initial.shape != first.initial_frequencies_hartree.shape
                or not np.allclose(initial, first.initial_frequencies_hartree, atol=1e-11, rtol=1e-8)):
            raise ValueError("channels in one total must share the initial state, modes, frequencies and energy reference")
        canonical = _canonical_state_label(channel.final_state) if explicit_spin_labels else None
        final_state = canonical or channel.final_state.strip().casefold()
        if final_state in final_states:
            raise ValueError(f"duplicate final state in ISC total: {channel.final_state}")
        final_states.add(final_state)
    return preparation


def replay_isc(argv):
    """Replay prepared ISC or reverse-ISC channels and export their rates.

    The result summary goes to stdout and timed progress goes to stderr.
    An unqualified total is retained with its channel diagnostics and exit code 2.
    """
    parser = argparse.ArgumentParser(prog="pyscf-esd isc", description=__doc__)
    parser.add_argument("channel", type=Path, nargs="+", metavar="CHANNEL.npz",
                        help="one prepared archive per distinct final electronic state")
    parser.add_argument("--width", type=float, required=True, metavar="CM^-1",
                        help="Gaussian standard deviation or Lorentzian half width at half maximum")
    parser.add_argument("--kernel", choices=("gaussian", "lorentzian"), default="gaussian")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--temperature", type=float, metavar="K", help="initial Boltzmann temperature (default 0 K)")
    group.add_argument("--level", type=_level, metavar="N1,N2,...", help="one prepared initial vibrational level")
    parser.add_argument("--method", choices=("correlation", "explicit"), default="correlation")
    parser.add_argument("--initial-max-quanta", type=int, help="initial thermal cutoff for explicit summation")
    parser.add_argument("--final-max-quanta", type=int, help="final cutoff for explicit summation")
    parser.add_argument("--max-overlaps", type=int, help="overlap budget for explicit summation")
    parser.add_argument("--output", type=Path, help="new output directory (default: first archive name with .isc)")
    add_verbosity_argument(parser)
    args = parser.parse_args(argv)
    output = args.output or args.channel[0].with_suffix(".isc")
    if output.exists():
        parser.error(f"result destination already exists: {output}")
    options = {key: val for key, val in (
        ("initial_max_quanta", args.initial_max_quanta), ("final_max_quanta", args.final_max_quanta),
        ("max_overlaps", args.max_overlaps),
    ) if val is not None}
    if args.method != "explicit" and options:
        parser.error("vibrational cutoff and overlap flags require --method explicit")

    progress = Progress(args.verbosity, "Intersystem crossing")
    try:
        channels = []
        for path in args.channel:
            progress(f"Reading prepared channel {path}")
            channels.append(load_isc_channel(path))
        progress("Checking common initial state, spin preparation and distinct final states", level=2)
        spin_preparation = _check_channels(channels)
        reverse = spin_preparation == "initial_triplet"
        direction = "Triplet-to-singlet" if reverse else "Singlet-to-triplet"
        spin_label = "Initial triplet population average" if reverse else "Triplet sum"
        broadening = ISCBroadening(kind=args.kernel, width_cm_inverse=args.width)
        if args.level is None:
            temperature = 0.0 if args.temperature is None else args.temperature
            preparation = ISCPreparation(temperature_kelvin=temperature)
            prep_label = f"Boltzmann, {temperature:g} K"
        else:
            preparation = ISCPreparation(initial_quanta=(args.level,), weights=(1.0,))
            prep_label = f"vibrational occupations {args.level}"
        width_label = "Gaussian sigma" if args.kernel == "gaussian" else "Lorentzian HWHM"
        results = []
        for index, channel in enumerate(channels, 1):
            progress(f"Solving channel {index}/{len(channels)}: {channel.initial_state} -> {channel.final_state} with {args.method}")
            with using_progress(progress):
                result = run_prepared_isc(channel, preparation=preparation, broadening=broadening,
                                          method=args.method, **options)
            results.append(result)
            progress(f"Channel {index} numerical qualification: {'complete' if result.converged else 'incomplete'}")
            progress(f"Qualified channel {index}: {'complete' if result.converged else 'incomplete'}; rate={result.total_rate_s_inverse:.8g} s^-1", level=2)
        converged = all(result.converged for result in results)
        total = fsum(result.total_rate_s_inverse for result in results)
        status = "complete" if converged else "incomplete"
        label = "Total kISC" if converged else "Unconverged estimate of total kISC"
        report = [
            f"{direction} intersystem crossing",
            "", "1. Rate summary", f"Numerical status  {status}",
            f"{label}  {total:.10g} s^-1",
            f"Electronic channels  {len(channels)}",
            *(["Interpretation  Retained total estimate; at least one channel failed numerical convergence."] if not converged else []),
            *(["Rate direction  Reverse ISC (kRISC); initial triplet populations weight each channel."] if reverse else
              ["Rate direction  Forward ISC; all three final triplet components are summed per channel."]),
            "", "2. Preparation and model assumptions",
            f"Initial preparation  {prep_label}", f"Resonance width  {args.width:g} cm^-1 ({width_label})",
            f"Nuclear method  {args.method}",
            "Model  Harmonic surfaces with Duschinsky rotation and displacement; constant and linear SOC.",
            "Width dependence  The normalized resonance kernel enters the rate; its width is a model input.",
            "Channel total  Incoherent sum over the distinct supplied final electronic states.",
            "SOC terms  Constant and linear amplitudes interfere; signed interference is included once in Total.",
        ]
        if reverse:
            channel = channels[0]
            populations = zip(channel.spin_basis, channel.spin_weights)
            report.append("Initial triplet populations  " + ", ".join(f"{spin}={weight:.8g}" for spin, weight in populations))
        report.extend(["", "3. Channel rates and numerical qualification"])
        channel_records = []
        channel_errors = []
        for index, (path, channel, result) in enumerate(zip(args.channel, channels, results), 1):
            gap_cm = channel.electronic_gap_hartree * HARTREE_TO_WAVENUMBER
            zpe_cm = channel.zero_point_correction_hartree * HARTREE_TO_WAVENUMBER
            report.extend([
                "", f"Channel {index}  {channel.initial_state} -> {channel.final_state}",
                f"Channel numerical status  {'complete' if result.converged else 'incomplete'}",
                f"Input archive  {path}",
                *([f"Prepared electronic data  {channel.source}"] if channel.source else []),
                f"Energy reference  {channel.energy_reference or 'not provided in archive'}",
                f"Vibrational modes  {len(channel.initial_frequencies_hartree)}",
                f"Electronic minimum gap (final - initial)  {gap_cm:.8g} cm^-1",
                f"Zero-point correction (final - initial)  {zpe_cm:.8g} cm^-1",
                f"0-0 gap (final - initial)  {gap_cm + zpe_cm:.8g} cm^-1",
                f"SOC expansion origin  {channel.expansion_origin}",
                "SOC at expansion origin in cm^-1 (real, imaginary)",
                *(f"  {spin}  {soc.real:.8g}  {soc.imag:.8g}"
                  for spin, soc in zip(channel.spin_basis, channel.soc_hartree * HARTREE_TO_WAVENUMBER)),
                "Spin component     Constant SOC       Linear SOC     Interference            Total  (s^-1)",
            ])
            for spin, const, linear, cross, rate in zip(channel.spin_basis, result.constant_rate_s_inverse,
                    result.linear_rate_s_inverse, result.interference_rate_s_inverse, result.rate_s_inverse):
                report.append(f"{spin:14} {const:16.8g} {linear:16.8g} {cross:16.8g} {rate:16.8g}")
            report.append("Component rows are resolved rates before initial spin-population weighting.")
            report.append(f"{spin_label}  {result.total_rate_s_inverse:.10g} s^-1")
            diagnostics = result.diagnostics
            component_errors = np.asarray(diagnostics["convergence_error_s_inverse"][-1])
            error = channel.spin_weights @ component_errors if reverse else component_errors.sum()
            channel_errors.append(float(error))
            report.extend([f"Numerical error estimate for {spin_label.lower()}  {error:.6g} s^-1",
                           f"Convergence criterion met  {bool(result.converged)}",
                           *_diagnostic_lines(diagnostics, channel.spin_weights if reverse else None)])
            channel_records.append({"input_archive": str(path.resolve()), "initial_state": channel.initial_state,
                                    "final_state": channel.final_state, "spin_basis": list(channel.spin_basis),
                                    "result": result.to_dict()})
        report.extend([
            "", "4. Total and interpretation", f"{label}  {total:.10g} s^-1",
            f"Sum of channel numerical error estimates  {fsum(channel_errors):.6g} s^-1",
            "Total qualification requires every supplied channel to meet its numerical criterion.",
            "Numerical errors describe the supplied harmonic model, not electronic-structure or linewidth uncertainty.",
            "", "5. Files and references",
            "report.txt  Human-readable total, spin components and channel qualification.",
            "rates.json  Full-precision rates, signed gaps, SOC terms and numerical diagnostics.",
            "Harmonic radiationless rates: Peng et al., Chem. Phys. 370, 215–222 (2010).",
            "  https://doi.org/10.1016/j.chemphys.2010.03.004",
            "Prepared ISC API: https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/docs/api-reference.md#prepared-intersystem-crossing",
            "Forward and reverse replay: https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/docs/command-line.md#prepared-intersystem-crossing-rates",
        ])
        body = "\n".join(report) + "\n"
        payload = {"schema_version": 1, "pyscf_esd_version": _package_version(), "status": status,
                   "kernel": args.kernel, "width_cm_inverse": args.width, "width_convention": width_label,
                   "method": args.method, "spin_preparation": spin_preparation,
                   "total_rate_s_inverse": total, "channels": channel_records}
        progress(f"Publishing ISC report and rates to {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            staged = Path(staging)
            (staged / "report.txt").write_text(body, encoding="utf-8")
            _write_json(staged / "rates.json", payload)
            output.mkdir()
            for filename in ("report.txt", "rates.json"):
                (staged / filename).rename(output / filename)
        print(body, end="")
        print(f"ISC report  {output / 'report.txt'}")
        progress.done("Completed" if converged else "Incomplete numerical result saved")
        return 0 if converged else 2
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"pyscf-esd isc: {error}", file=sys.stderr)
        return 2
