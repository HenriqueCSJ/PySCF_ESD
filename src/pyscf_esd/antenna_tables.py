"""Full-precision CSV views of the canonical prepared-antenna JSON report.

Contract: filenames and headers are stable; an optional section produces no
file when absent. ``NA`` means a JSON null or an absent optional field, never
zero. JSON remains canonical when those two missingness states must be
distinguished. Tidy scalar tables additionally declare ``value_status``;
a null integration horizon means ``all_time``. Numeric values use Python's
round-trip string representation with no rounding, resampling or conversion.
Transition indices and sample indices are zero based and retain report order.
Units are either explicit columns or part of the original quantity header.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from pathlib import Path


_NA = "NA"


def _cell(value):
    if value is None:
        return _NA
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Real) and not isfinite(value):
        raise ValueError("antenna CSV values must be finite or JSON null")
    return value


def _write(output, name, fields, rows):
    with (output / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})
    return name


def _aligned(times, values, label):
    if len(values) != len(times):
        raise ValueError(f"{label} does not match its exported axis")
    return enumerate(zip(times, values))


def _leaves(value, path=()):
    """Yield scalar report leaves, retaining dictionary labels in the path."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, (*path, str(key)))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, str(index)))
    else:
        yield path, value


def _scalar_row(path, value, unit, denominator):
    quantity = path[-1]
    return {
        "source_path": "/" + "/".join(part.replace("~", "~0").replace("/", "~1") for part in path),
        "quantity": quantity,
        "value": value,
        "unit": unit,
        "denominator": denominator,
        "value_status": ("all_time" if value is None and quantity in
                         ("integration_horizon_s", "integrated_horizon_s") else
                         "undefined" if value is None else "present"),
        "value_type": "boolean" if isinstance(value, bool) else
                      "number" if isinstance(value, Real) or value is None else "text",
    }


def _quant_contract(path):
    """Units/denominators of the current report's scalar observables."""
    name = path[-1]
    joined = "/".join(path)
    if name in ("integration_horizon_s", "integrated_horizon_s"):
        return "s", "not_applicable"
    if "first_hit_probability" in path:
        return "1", "initial_excitation"
    if "unbounded_event_counts" in path:
        return "not_applicable", "not_applicable"
    if "first_metal_entry_per_absorbed_photon" in path:
        return "1", "absorbed_photon"
    if ("first_metal_entry_per_ligand_excitation" in path or
            "donor_to_metal_first_entry_probabilities" in path):
        return "1", "ligand_excitation" if "donor_to_metal" not in joined else "specified_donor_excitation"
    if "terminal_budget_per_absorbed_photon" in path:
        return "1", "absorbed_photon"
    if "events_per_absorbed_photon" in joined:
        return "event", "absorbed_photon"
    if "photons_per_initial_excitation" in joined:
        return "photon", "initial_excitation"
    if "photons_per_absorbed_photon" in name:
        return "photon", "absorbed_photon"
    if "photons_per_ligand_excitation" in name:
        return "photon", "ligand_excitation"
    if "photons_per_direct_metal_excitation" in name:
        return "photon", "direct_metal_excitation"
    if name == "metal_photons_conditional_on_first_metal_entry_from_ligand":
        return "photon", "first_metal_entry_from_ligand"
    if name == "metal_capture_probability_per_ligand_excitation":
        return "1", "ligand_excitation"
    if name in ("initial_ligand_fraction", "initial_metal_fraction"):
        return "1", "absorbed_photon"
    if name == "ligand_to_direct_metal_yield_ratio":
        return "1", "direct_metal_photon_yield"
    raise ValueError(f"no antenna CSV quantity contract for {'/'.join(path)}")


def _experiment_contract(estimator, quantity):
    if quantity in ("method", "status"):
        return "not_applicable", "not_applicable"
    if "l_mol_inverse_cm_inverse" in quantity:
        return "L mol^-1 cm^-1", "not_applicable"
    if quantity == "wavelength_nm":
        return "nm", "not_applicable"
    if "rate" in quantity:
        return "s^-1", "not_applicable"
    if "lifetime" in quantity or quantity in ("paired_sigma_s", "reference_sigma_s"):
        return "s", "not_applicable"
    if "quantum_yield" in quantity or quantity in ("ligand_excited_sigma", "directly_excited_sigma"):
        if estimator == "sensitization":
            basis = "absorbed_ligand_photon" if quantity.startswith("ligand_") else "direct_metal_excitation"
        elif estimator == "metal_decay":
            basis = "emitting_metal_level_excitation"
        else:
            basis = "absorbed_photon"
        return "1", basis
    if "efficiency" in quantity:
        return "1", "matched_reference"
    if quantity == "correlation":
        return "1", "not_applicable"
    raise ValueError(f"no experimental CSV quantity contract for {estimator}/{quantity}")


def write_antenna_tables(output: Path, report: dict) -> tuple[str, ...]:
    """Write typed CSV views; return filenames relative to ``output``.

    This function exports report values only. It neither runs a model nor
    derives additional decay rates, efficiencies, axes, or uncertainties.
    Existing matching files are overwritten; directory lifecycle belongs to
    the caller. Unsupported scalar quantities fail rather than guess a unit.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    quant = report.get("quantification", {})
    pl = report.get("photoluminescence", {})
    channels = {row["transition_index"]: row for row in quant.get("transfer_channels", ())}

    if "transitions" in report:
        fields = ("transition_index", "source", "target", "kind", "direction", "photon_band",
                  "rate_s_inverse", "rate_unit", "rate_origin", "isolated_channel_time_s", "events_per_initial_excitation",
                  "events_per_absorbed_photon", "events_per_ligand_excitation", "event_unit",
                  "donor_minus_acceptor_ev", "coupling_magnitude_ev", "energy_unit",
                  "fcwd_ev_inverse", "fcwd_error_ev_inverse", "gap_00_ev", "fcwd_unit", "vibrational_density_method")
        rows = []
        for index, transition in enumerate(report["transitions"]):
            row = {key: transition.get(key) for key in fields}
            row.update({key: channels.get(index, {}).get(key) for key in
                        ("direction", "events_per_absorbed_photon", "events_per_ligand_excitation")})
            density = transition.get("vibrational_density", {})
            row.update(transition_index=index, rate_unit="s^-1", event_unit="event",
                       energy_unit="eV", fcwd_unit="eV^-1",
                       fcwd_error_ev_inverse=density.get("error_ev_inverse"),
                       gap_00_ev=density.get("gap_00_ev"), vibrational_density_method=density.get("method"))
            rows.append(row)
        written.append(_write(output, "antenna_transitions.csv", fields, rows))

    if "state_decay" in report:
        fields = ("state_index", "state", "state_energy_ev", "initial_population", "total_exit_rate_s_inverse",
                  "radiative_exit_rate_s_inverse", "nonradiative_exit_rate_s_inverse",
                  "single_visit_lifetime_s", "radiative_lifetime_s", "single_visit_radiative_branch",
                  "single_visit_nonradiative_branch", "energy_unit", "rate_unit", "lifetime_unit", "branch_unit")
        energies = report.get("state_energies_ev", [None] * len(report["states"]))
        if len(energies) != len(report["states"]):
            raise ValueError("state energies do not match exported states")
        rows = []
        for index, (state, energy) in enumerate(zip(report["states"], energies)):
            row = {key: report["state_decay"].get(state, {}).get(key) for key in fields}
            row.update(state_index=index, state=state, state_energy_ev=energy,
                       initial_population=report.get("initial_population", {}).get(state), energy_unit="eV",
                       rate_unit="s^-1", lifetime_unit="s", branch_unit="1")
            rows.append(row)
        written.append(_write(output, "antenna_state_decay.csv", fields, rows))

    times = report.get("times_s", [])
    if "populations" in report:
        rows = []
        for index, (time, values) in _aligned(times, report["populations"], "populations"):
            if len(values) != len(report["states"]):
                raise ValueError("population row does not match exported states")
            rows.extend(dict(sample_index=index, time_s=time, state=state, population=value,
                             population_unit="1", denominator="initial_excitation")
                        for state, value in zip(report["states"], values))
        written.append(_write(output, "antenna_time_populations.csv",
                              ("sample_index", "time_s", "state", "population", "population_unit", "denominator"), rows))

    if "photoluminescence" in report:
        rows = []

        def trace(values, quantity, unit, *, band=None, line=None):
            for index, (time, value) in _aligned(times, values, quantity):
                rows.append(dict(sample_index=index, time_s=time, quantity=quantity,
                                 photon_band=band, transition_index=None if line is None else line["transition_index"],
                                 source=None if line is None else line["source"],
                                 target=None if line is None else line["target"], value=value,
                                 unit=unit, denominator="initial_excitation"))

        if "total_photon_flux_s_inverse" in pl:
            trace(pl["total_photon_flux_s_inverse"], "total_photon_flux_s_inverse", "photon s^-1")
        for band, values in pl.get("band_photon_flux_s_inverse", {}).items():
            trace(values, "band_photon_flux_s_inverse", "photon s^-1", band=band)
        for line in pl.get("lines", ()):
            trace(line["photon_flux_s_inverse"], "line_photon_flux_s_inverse", "photon s^-1", band=line.get("photon_band"), line=line)
            trace(line["radiant_power_watt"], "line_radiant_power_watt", "W", band=line.get("photon_band"), line=line)
        written.append(_write(output, "antenna_time_traces.csv",
                              ("sample_index", "time_s", "quantity", "photon_band", "transition_index",
                               "source", "target", "value", "unit", "denominator"), rows))
        fields = ("transition_index", "source", "target", "photon_band", "photon_wavenumber_cm_inverse",
                  "photon_energy_ev", "photon_energy_joule", "vacuum_wavelength_nm", "rate_origin", "rate_s_inverse",
                  "vacuum_electric_rate_s_inverse", "vacuum_magnetic_rate_s_inverse",
                  "electric_strength_ea0_squared", "magnetic_strength_mu_b_squared", "electric_medium_factor",
                  "magnetic_medium_factor", "upper_degeneracy", "fraction_of_source_radiative_exit_rate",
                  "photons_per_initial_excitation",
                  "radiant_energy_joule_per_initial_excitation", "rate_unit", "yield_unit", "yield_denominator")
        rows = []
        for line in pl.get("lines", ()):
            row = {key: line.get(key) for key in fields}
            row.update(rate_unit="s^-1", yield_unit="photon", yield_denominator="initial_excitation")
            rows.append(row)
        if rows:
            written.append(_write(output, "antenna_resolved_lines.csv", fields, rows))

    if "spectrum" in report:
        spectrum = report["spectrum"]
        rows = [dict(sample_index=index, wavenumber_cm_inverse=wave,
                     photon_density_per_cm_inverse_per_initial_excitation=value,
                     gaussian_sigma_cm_inverse=spectrum["gaussian_sigma_cm_inverse"],
                     axis_unit="cm^-1", density_unit="photon (cm^-1)^-1", denominator="initial_excitation")
                for index, (wave, value) in _aligned(spectrum["wavenumbers_cm_inverse"],
                    spectrum["photon_density_per_cm_inverse_per_initial_excitation"], "emission spectrum")]
        written.append(_write(output, "antenna_spectrum.csv",
                              ("sample_index", "wavenumber_cm_inverse", "photon_density_per_cm_inverse_per_initial_excitation",
                               "gaussian_sigma_cm_inverse", "axis_unit", "density_unit", "denominator"), rows))

    if "excitation_spectrum" in quant:
        scan = quant["excitation_spectrum"]
        waves = scan["wavelength_nm"]
        rows = []
        for key, curves in scan.items():
            if key == "wavelength_nm":
                continue
            labeled = curves.items() if isinstance(curves, Mapping) else ((None, curves),)
            for label, curve in labeled:
                unit = "1" if "fractions" in key else "photon" if "photons" in key else "L mol^-1 cm^-1"
                denominator = "absorbed_photon" if unit in ("1", "photon") else "not_applicable"
                for index, (wave, value) in _aligned(waves, curve, key):
                    rows.append(dict(sample_index=index, wavelength_nm=wave, quantity=key,
                                     state=label if "fractions" in key else None,
                                     excitation_group=label if "contributions" in key else None,
                                     value=value, unit=unit, denominator=denominator))
        written.append(_write(output, "antenna_brightness.csv",
                              ("sample_index", "wavelength_nm", "quantity", "state", "excitation_group",
                               "value", "unit", "denominator"), rows))

    scalar_fields = ("source_path", "quantity", "value", "unit", "denominator", "value_status", "value_type")
    scalar = {}
    for key in ("integrated_horizon_s", "first_hit_probability"):
        if key in report:
            scalar[key] = report[key]
    if "photoluminescence" in report:
        scalar["photoluminescence"] = {key: value for key, value in pl.items()
            if key not in ("lines", "total_photon_flux_s_inverse", "band_photon_flux_s_inverse")}
    if "quantification" in report:
        scalar["quantification"] = {key: value for key, value in quant.items()
            if key not in ("transfer_channels", "direct_ligand_metal_pair_rates", "excitation_spectrum")}
    if scalar:
        rows = [_scalar_row(path, value, *_quant_contract(path)) for path, value in _leaves(scalar)]
        written.append(_write(output, "antenna_quantification.csv", scalar_fields, rows))
    if "direct_ligand_metal_pair_rates" in quant:
        rows = [{**row, "rate_unit": "s^-1"} for row in quant["direct_ligand_metal_pair_rates"]]
        written.append(_write(output, "antenna_transfer_pair_rates.csv",
                              ("direction", "source", "target", "rate_s_inverse", "rate_unit"), rows))
    if "experiment" in report:
        rows = []
        for estimator, values in report["experiment"].items():
            for quantity, value in values.items():
                row = _scalar_row(("experiment", estimator, quantity), value,
                                  *_experiment_contract(estimator, quantity))
                row.update(estimator=estimator,
                           uncertainty_semantics="standard_uncertainty" if "sigma" in quantity else "not_applicable")
                rows.append(row)
        written.append(_write(output, "antenna_experiment.csv",
                              ("estimator", *scalar_fields, "uncertainty_semantics"), rows))
    if "energy_alignment" in report:
        alignment = report["energy_alignment"]
        rows = [
            {
                **level, "ion": alignment["ion"], "ligand_triplet": alignment["ligand_triplet_label"],
                "ligand_triplet_cm_inverse": alignment["ligand_triplet_cm_inverse"],
                "latva_threshold_cm_inverse": (
                    alignment["latva_threshold_cm_inverse"] if level["latva_status"] is not None else None
                ),
                "energy_reference": alignment["energy_reference"],
                "reference_ids": " | ".join(alignment["reference_ids"]),
            }
            for level in alignment["levels"]
        ]
        written.append(_write(output, "antenna_energy_alignment.csv",
                              ("ion", "ligand_triplet", "ligand_triplet_cm_inverse", "state",
                               "energy_cm_inverse", "gap_cm_inverse", "gap_ev", "forward_energy_order",
                               "latva_threshold_cm_inverse", "latva_status", "energy_reference", "reference_ids"),
                              rows))
    if report.get("references"):
        rows = [{**ref, "sections": " | ".join(ref["sections"])} for ref in report["references"]]
        written.append(_write(output, "antenna_references.csv",
                              ("id", "scope", "citation", "title", "url", "sections"), rows))
    return tuple(written)
