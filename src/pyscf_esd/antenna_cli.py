"""Replay prepared lanthanide antenna photophysics."""

import argparse
import json
from dataclasses import asdict
from math import isfinite
from numbers import Real
from pathlib import Path

from ._harmonic_golden_rule import HarmonicBroadening, HarmonicPreparation
from ._output import Progress, add_verbosity_argument, report_progress, using_progress
from .antenna_alignment import diagnose_antenna_alignment
from .antenna_branching_fit import fit_antenna_branching
from .antenna_emission import EmissionLine
from .antenna_experiment import (
    estimate_donor_transfer, estimate_metal_brightness, estimate_metal_decay, estimate_sensitization,
)
from .antenna_kinetics import Transition
from .antenna_observables import quantify_antenna
from .antenna_references import antenna_references
from .antenna_reporting import publish_antenna_report
from .antenna_transfer import TransferChannel, harmonic_fcwd, sampled_spectral_overlap
from .antenna_workflow import AntennaPhotophysics, broaden_antenna_emission, emission_wavenumber_from_levels


def _complex_scalar(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        return value
    if (isinstance(value, list) and len(value) == 2
            and all(isinstance(x, Real) and not isinstance(x, bool) for x in value)):
        return complex(*value)
    raise ValueError("supply an amplitude as a real number or [real, imaginary]")


def _state_spacing(energies, source, target):
    upper, lower = energies.get(source), energies.get(target)
    if upper is None or lower is None:
        return None
    return upper - lower


def _transfer(data, energies):
    options = dict(data)
    coupling = _complex_scalar(options.pop("coupling_ev"))
    density_models = {"fcwd_ev_inverse", "sampled_overlap", "harmonic"} & options.keys()
    if len(density_models) != 1:
        raise ValueError("each transfer needs exactly one FCWD source")
    model = density_models.pop()
    if model == "sampled_overlap":
        density = sampled_spectral_overlap(**options.pop(model))
        diagnostics = {"method": "normalized_sampled_overlap"}
    elif model == "harmonic":
        harmonic = dict(options.pop(model))
        gap = options.get("gap_ev")
        if gap is None:
            gap = _state_spacing(energies, options["donor"], options["acceptor"])
        if gap is None:
            raise ValueError("harmonic FCWD needs gap_ev or both transfer state energies")
        harmonic["broadening"] = HarmonicBroadening(**harmonic["broadening"])
        harmonic["preparation"] = HarmonicPreparation(**harmonic.get("preparation", {}))
        result = harmonic_fcwd(**harmonic, gap_ev=gap)
        density = result.fcwd_ev_inverse
        diagnostics = {"method": "harmonic", **result.to_dict()}
        options["gap_ev"] = gap
    else:
        density = options.pop(model)
        diagnostics = {"method": "supplied"}
    return TransferChannel(**options, coupling_ev=coupling, fcwd_ev_inverse=density), diagnostics


def _emission(data, energies):
    options = dict(data)
    if "photon_wavenumber_cm_inverse" not in options:
        upper, lower = energies.get(options["source"]), energies.get(options["target"])
        if upper is None or lower is None:
            raise ValueError("each line needs a wavenumber or both emitting and terminal state energies")
        options["photon_wavenumber_cm_inverse"] = emission_wavenumber_from_levels(upper, lower)
    moment_keys = {"electric_moment_ea0", "magnetic_moment_mu_b"} & options.keys()
    if moment_keys:
        for key in moment_keys:
            options[key] = [_complex_scalar(value) for value in options[key]]
        return EmissionLine.from_moments(**options)
    return EmissionLine(**options)


def _experimental_estimates(data):
    if not isinstance(data, dict) or not data:
        raise ValueError("experiment must contain at least one set of measured inputs")
    estimators = {
        "donor_transfer": estimate_donor_transfer,
        "metal_decay": estimate_metal_decay,
        "sensitization": estimate_sensitization,
        "brightness": estimate_metal_brightness,
    }
    if data.keys() - estimators.keys():
        raise ValueError(f"unknown experimental estimators: {sorted(data.keys() - estimators.keys())}")
    return {label: asdict(estimators[label](**options)) for label, options in data.items()}


def replay_antenna_data(data) -> dict:
    """Evaluate a versioned prepared antenna model and return numerical results.

    Input may supply a kinetic network, measured inputs, or an energy
    alignment. This function returns data for the report writers.
    """
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("prepared antenna model requires schema_version 1")
    allowed = {"schema_version", "states", "rates", "transfers", "emission_lines", "conditions",
               "initial", "times_s", "horizon_s", "first_hit", "spectrum", "quantification", "experiment",
               "energy_alignment", "references", "branching"}
    unknown = data.keys() - allowed
    if unknown:
        raise ValueError(f"unknown prepared antenna fields: {', '.join(sorted(unknown))}")
    conditions = data.get("conditions", {})
    if not isinstance(conditions, dict) or any(
        not isinstance(key, str) or not key.strip()
        or not (isinstance(value, str) or (type(value) in (int, float) and isfinite(value)))
        for key, value in conditions.items()
    ):
        raise ValueError("conditions must map labels to text or finite numeric values")
    supplemental = {"conditions": conditions} if "conditions" in data else {}
    if "experiment" in data:
        report_progress("Evaluating rates and yields from measured inputs")
        supplemental["experiment"] = _experimental_estimates(data["experiment"])
    if "energy_alignment" in data:
        report_progress("Comparing ligand triplet and metal energy levels")
        supplemental["energy_alignment"] = diagnose_antenna_alignment(**data["energy_alignment"])
    if "states" not in data and ({"experiment", "energy_alignment"} & supplemental.keys()):
        if data.keys() - {"schema_version", "experiment", "conditions", "references", "energy_alignment"}:
            raise ValueError("kinetic settings require a states field")
        references = antenna_references(supplemental, data.get("references", ()))
        return {"schema_version": 1, **supplemental, "references": references}
    states = data["states"]
    if not isinstance(states, (list, dict)):
        raise ValueError("states must be a list of labels or a mapping to energies in eV")
    energies = states if isinstance(states, dict) else {}
    report_progress(f"Preparing the kinetic network  |  {len(states)} states")
    transfer_data = []
    transfers = data.get("transfers", ())
    for index, row in enumerate(transfers, 1):
        report_progress(f"Evaluating transfer channel {index}/{len(transfers)}", level=2)
        transfer_data.append(_transfer(row, energies))
    model = AntennaPhotophysics(
        states,
        rates=[Transition(**row) for row in data.get("rates", ())],
        transfers=[channel for channel, _ in transfer_data],
        emission_lines=[_emission(row, energies) for row in data.get("emission_lines", ())],
    )
    report_progress(f"Propagating populations and integrating the emission  |  {len(data['times_s'])} time points")
    report = model.simulate(
        data["times_s"], data["initial"], horizon_s=data.get("horizon_s"), first_hit=data.get("first_hit"),
    )
    start = len(data.get("rates", ()))
    for index, (_, diagnostics) in enumerate(transfer_data, start):
        report["transitions"][index]["vibrational_density"] = diagnostics
    if "spectrum" in data:
        report_progress("Broadening the resolved emission lines")
        report["spectrum"] = broaden_antenna_emission(report, **data["spectrum"])
    if "quantification" in data:
        report_progress("Quantifying capture, losses and sensitized emission")
        report["quantification"] = quantify_antenna(
            model.network, data["initial"], horizon_s=data.get("horizon_s"), **data["quantification"],
        )
    if "branching" in data:
        report_progress("Profiling the transfer branches against the supplied optical traces")
        report["branching"] = fit_antenna_branching(model.network, data["initial"], **data["branching"])
    report = {"schema_version": 1, **supplemental, **report}
    report["references"] = antenna_references(report, data.get("references", ()))
    return report


def replay_antenna(argv: list[str]) -> int:
    """Write antenna reports and print the numerical JSON path to stdout."""
    parser = argparse.ArgumentParser(prog="pyscf-esd antenna", description=__doc__)
    parser.add_argument("model", type=Path, help="versioned prepared antenna JSON")
    parser.add_argument("--output", type=Path, help="new result directory (default: input name with .antenna)")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=None,
                        help="render PNG and SVG figures (default: when Matplotlib is installed)")
    add_verbosity_argument(parser)
    args = parser.parse_args(argv)
    output = args.output or args.model.with_suffix(".antenna")
    progress = Progress(args.verbosity, "Lanthanide antenna photophysics")
    try:
        progress(f"Reading prepared model: {args.model.name}")
        model = json.loads(args.model.read_text(encoding="utf-8-sig"))
        with using_progress(progress):
            report = replay_antenna_data(model)
        progress("Writing photophysics reports and numerical exports")
        publish_antenna_report(output, report, plots=args.plots)
    except (KeyError, OSError, TypeError, ValueError, ArithmeticError, RuntimeError) as error:
        parser.error(str(error))
    progress.done(f"Report: {output / 'report.txt'}")
    print(output / "antenna.json")
    return 0
