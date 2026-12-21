"""Human-readable summaries and numerical exports for antenna replay."""

from decimal import Decimal, localcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import wrap


_EXPERIMENT_SUMMARIES = {
    "donor_transfer": (
        ("paired_lifetime_s", "Donor lifetime with acceptor", "s", "paired_sigma_s"),
        ("reference_lifetime_s", "Reference donor lifetime", "s", "reference_sigma_s"),
        ("contrast_rate_s", "Matched-lifetime transfer rate contrast", "s^-1", "rate_sigma_s"),
        ("contrast_efficiency", "Conditional transfer efficiency contrast", "fraction", "efficiency_sigma"),
    ),
    "metal_decay": (
        ("lifetime_s", "Observed emitter lifetime", "s", "lifetime_sigma_s"),
        ("radiative_lifetime_s", "Radiative lifetime input", "s", "radiative_lifetime_sigma_s"),
        ("intrinsic_quantum_yield", "Intrinsic metal yield", "photons per absorbed photon",
         "intrinsic_quantum_yield_sigma"),
        ("total_rate_s", "Total decay rate", "s^-1", "total_rate_sigma_s"),
        ("radiative_rate_s", "Radiative decay rate", "s^-1", "radiative_rate_sigma_s"),
        ("nonradiative_rate_s", "Nonradiative decay rate", "s^-1", "nonradiative_rate_sigma_s"),
    ),
    "sensitization": (
        ("ligand_excited_metal_quantum_yield", "Metal yield after ligand excitation",
         "photons per absorbed photon", "ligand_excited_sigma"),
        ("directly_excited_metal_quantum_yield", "Intrinsic metal yield reference",
         "photons per absorbed photon", "directly_excited_sigma"),
        ("apparent_efficiency", "Ligand-to-direct metal yield ratio", "ratio", "efficiency_sigma"),
    ),
    "brightness": (
        ("wavelength_nm", "Excitation wavelength", "nm", None),
        ("molar_absorptivity_l_mol_inverse_cm_inverse", "Molar absorptivity", "L mol^-1 cm^-1",
         "molar_absorptivity_sigma_l_mol_inverse_cm_inverse"),
        ("metal_quantum_yield", "Metal yield", "photons per absorbed photon", "metal_quantum_yield_sigma"),
        ("brightness_l_mol_inverse_cm_inverse", "Metal brightness", "L mol^-1 cm^-1",
         "brightness_sigma_l_mol_inverse_cm_inverse"),
    ),
}


def _quantity(value, units="", sigma=None):
    if value is None:
        return "NA"
    suffix = f" {units}" if units else ""
    if sigma is None or sigma == 0:
        uncertainty = "" if sigma is None else f" ± {sigma}"
        return f"{value:.6g}{uncertainty}{suffix}"
    value, sigma = Decimal(str(value)), Decimal(str(sigma))
    with localcontext() as context:
        # Span the exponents of finite double-precision estimates.
        context.prec = 650
        place = Decimal(1).scaleb(sigma.adjusted() - 1)
        rounded = sigma.quantize(place)
        place = Decimal(1).scaleb(rounded.adjusted() - 1)
        value = value.quantize(place)
        rounded = rounded.quantize(place)
        exponent = max(value.adjusted() if value else rounded.adjusted(), rounded.adjusted())
        if exponent < -3 or exponent >= 4:
            return f"({value.scaleb(-exponent):f} ± {rounded.scaleb(-exponent):f})e{exponent:+d}{suffix}"
        return f"{value:f} ± {rounded:f}{suffix}"


def _text_note(lines, text, *, indent=2, continuation=None):
    """Wrap prose without splitting identifiers, DOI URLs, or numeric tokens."""
    lines.extend(wrap(str(text), width=100, initial_indent=" " * indent,
                      subsequent_indent=" " * (indent if continuation is None else continuation),
                      break_long_words=False, break_on_hyphens=False) or [" " * indent])


def _text_section(lines, title):
    lines.extend(("", title, "-" * len(title)))


def _text_fields(lines, fields):
    fields = list(fields)
    width = min(48, max((len(label) for label, _ in fields), default=0))
    for label, value in fields:
        _text_note(lines, f"{label:<{width}} : {value}", continuation=4)


def _text_table(lines, headers, rows, *, numeric=()):
    """Use aligned columns, wrapping long text rather than truncating it."""
    rows = [tuple(str(value) for value in row) for row in rows]
    if not rows:
        return
    cells = [tuple(headers), *rows]
    widths = [max(len(row[index]) for row in cells) for index in range(len(headers))]
    minima = [max(len(word) for row in cells for word in row[index].split()) for index in range(len(headers))]
    available = 98 - 3 * (len(headers) - 1)
    while sum(widths) > available:
        candidates = [index for index, width in enumerate(widths) if width > max(12, minima[index])]
        if not candidates:
            break
        widest = max(candidates, key=lambda index: widths[index])
        widths[widest] -= 1

    def append_row(row, *, heading=False):
        wrapped = [wrap(cell, width=width, break_long_words=False, break_on_hyphens=False) or [""]
                   for cell, width in zip(row, widths)]
        for part in range(max(map(len, wrapped))):
            rendered = []
            for index, (pieces, width) in enumerate(zip(wrapped, widths)):
                cell = pieces[part] if part < len(pieces) else ""
                rendered.append(cell.rjust(width) if index in numeric and not heading else cell.ljust(width))
            lines.append("  " + "   ".join(rendered).rstrip())

    append_row(headers, heading=True)
    lines.append("  " + "   ".join("-" * width for width in widths))
    for row in rows:
        append_row(row)


def _text_sources(lines, report, *sections, reference_ids=()):
    for scope, label in (("data", "Input data"), ("method", "Method context")):
        identifiers = [paper["id"] for paper in report.get("references", ())
                       if paper.get("scope", "method") == scope
                       and (paper["id"] in reference_ids or set(sections).intersection(paper.get("sections", ())))]
        if identifiers:
            _text_note(lines, f"{label}: " + ", ".join(f"[{identifier}]" for identifier in identifiers))


def _text_time(value, sigma=None):
    if value is None:
        return "NA"
    for scale, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns"), (1e-12, "ps"), (1e-15, "fs")):
        if abs(value) >= scale:
            factor = Decimal(str(scale))
            return _quantity(float(Decimal(str(value)) / factor), unit,
                             None if sigma is None else Decimal(str(sigma)) / factor)
    return _quantity(value, "s", sigma)


def format_antenna_report(report: dict) -> str:
    """Format available antenna results, units, uncertainties, and references."""
    title = "PySCF ESD — antenna photophysics"
    lines = [title, "=" * len(title)]
    conditions = report.get("conditions", {})
    if conditions.get("sample") is not None:
        _text_note(lines, f"Sample: {conditions['sample']}")
    if conditions.get("data_basis") is not None:
        _text_note(lines, f"Data basis: {conditions['data_basis']}")

    summary = []
    aligned = report.get("energy_alignment")
    experiment = report.get("experiment", {})
    if aligned:
        summary.extend((f"{aligned['ligand_triplet_label']} − {state['state']} gap",
                        _quantity(state["gap_cm_inverse"], "cm^-1")) for state in aligned["levels"]
                       if state["latva_status"] is not None
                       or (len(aligned["levels"]) == 1 and "states" not in report and not experiment))
        if aligned.get("latva_threshold_cm_inverse") is not None:
            summary.append(("Empirical Latva screening threshold",
                            _quantity(aligned["latva_threshold_cm_inverse"], "cm^-1")))
    if "donor_transfer" in experiment:
        donor = experiment["donor_transfer"]
        summary.append(("Matched-lifetime transfer rate contrast",
                        _quantity(donor["contrast_rate_s"], "s^-1", donor.get("rate_sigma_s"))))
    if "sensitization" in experiment:
        result = experiment["sensitization"]
        summary.append(("Measured ligand-to-direct metal yield ratio",
                        _quantity(result["apparent_efficiency"], "ratio", result.get("efficiency_sigma"))))
    if "photoluminescence" in report:
        summary.append(("Prepared-network total emission" if "branching" in report else "Model total emission",
                        _quantity(report["photoluminescence"]["total_photons_per_initial_excitation"],
                                  "photons per absorbed photon")))
    branching = report.get("branching")
    if branching:
        from .antenna_branching_output import branching_headline, branching_rows

        summary.insert(0, ("Transfer branching", branching_headline(branching)))
    if summary:
        _text_section(lines, "Key results")
        _text_fields(lines, summary)
    _text_note(lines, "NA = unavailable or undefined; a missing uncertainty is not a zero uncertainty.")

    remaining_conditions = [(key.replace("_", " ").capitalize(), value) for key, value in conditions.items()
                            if key not in ("sample", "data_basis")]
    if remaining_conditions:
        _text_section(lines, "Conditions supplied with the input")
        _text_fields(lines, remaining_conditions)
        _text_sources(lines, report, "data")

    if branching:
        _text_section(lines, "Transfer branching")
        _text_note(lines, "Branching results describe the fitted scenario. General population and emission sections describe the prepared input network.")
        _text_fields(lines, branching_rows(branching, _quantity))
        for reason in branching["reasons"]:
            _text_note(lines, reason)
        channels = [(name, model.replace("_", " "), window, str(score["n"]), f"{score['nrmse']:.2%}")
                    for name, trace in branching["traces"].items()
                    for model, scores in trace["scores"].items() for window, score in scores.items()]
        _text_table(lines, ("Trace", "Model", "Window", "Samples", "NRMSE"), channels, numeric=(3, 4))
        _text_sources(lines, report, "branching")

    if aligned:
        _text_section(lines, "Ligand–metal energy alignment")
        _text_sources(lines, report, "energy_alignment", reference_ids=aligned.get("reference_ids", ()))
        _text_fields(lines, (("Ion", aligned["ion"]),
                             (aligned["ligand_triplet_label"], _quantity(aligned["ligand_triplet_cm_inverse"], "cm^-1")),
                             ("Energy reference", aligned["energy_reference"])))
        lines.append("")
        _text_table(lines, ("Metal state", "E / cm^-1", "Gap / cm^-1", "Order", "Latva screen"),
                    ((state["state"], _quantity(state["energy_cm_inverse"]), _quantity(state["gap_cm_inverse"]),
                      state["forward_energy_order"], "NA" if state["latva_status"] is None
                      else state["latva_status"].replace("_", " ")) for state in aligned["levels"]), numeric=(1, 2))
        _text_note(lines, "Gap = ligand triplet energy − metal level energy; order describes ligand-to-metal transfer.")
        _text_note(lines, aligned["interpretation"])

    if "states" in report:
        horizon = report["integrated_horizon_s"]
        _text_section(lines, "Kinetic model")
        _text_sources(lines, report, "kinetics")
        initial = (f"{state} {_quantity(weight)}" for state, weight in report["initial_population"].items() if weight)
        _text_fields(lines, (("Integration window", "all time" if horizon is None else _text_time(horizon)),
                             ("Initial population per absorbed photon", ", ".join(initial))))
        lines.extend(("", "  State decay (single visit; all exit rates in s^-1)"))
        _text_table(lines, ("State", "Lifetime", "Total", "Radiative", "Nonradiative"),
                    ((state, _text_time(decay["single_visit_lifetime_s"]),
                      _quantity(decay["total_exit_rate_s_inverse"]), _quantity(decay["radiative_exit_rate_s_inverse"]),
                      _quantity(decay["nonradiative_exit_rate_s_inverse"]))
                     for state, decay in report["state_decay"].items()), numeric=(1, 2, 3, 4))
        _text_note(lines, "Nonradiative state exits include internal transfer and relaxation.")

        pl = report["photoluminescence"]
        _text_section(lines, "Integrated emission")
        _text_sources(lines, report, "emission")
        _text_fields(lines, (("Total emission", _quantity(pl["total_photons_per_initial_excitation"],
                                                        "photons per absorbed photon")),
                             ("Emission represented by resolved lines",
                              _quantity(pl["resolved_photons_per_initial_excitation"], "photons per absorbed photon")),
                             ("Radiative lines with an assigned energy", len(pl["lines"]))))
        if pl["lines"]:
            lines.append("")
            _text_table(lines, ("Transition", "Vacuum / nm", "Rate / s^-1", "Photons / absorbed photon"),
                        ((f"{line['source']} → {line['target'] or 'external sink'}",
                          _quantity(line["vacuum_wavelength_nm"]), _quantity(line["rate_s_inverse"]),
                          _quantity(line["photons_per_initial_excitation"])) for line in pl["lines"]), numeric=(1, 2, 3))
        if pl["unbounded_event_counts"]:
            _text_note(lines, "The infinite-time network has unbounded event counts. Use a finite integration window.")

    if "spectrum" in report:
        spectrum = report["spectrum"]
        _text_section(lines, "Broadened emission")
        _text_fields(lines, (("Gaussian standard deviation", _quantity(spectrum["gaussian_sigma_cm_inverse"], "cm^-1")),
                             ("Sampled spectral area", _quantity(spectrum["sampled_photons_per_initial_excitation"],
                                                                 "photons per absorbed photon")),
                             ("Sampled area / resolved photon yield",
                              _quantity(spectrum["sampled_area_to_resolved_yield_ratio"], "ratio"))))

    if "quantification" in report:
        info = report["quantification"]
        _text_section(lines, "Antenna quantification")
        _text_sources(lines, report, "transfer")
        _text_fields(lines, ((label, _quantity(info[key], unit)) for key, label, unit in (
            ("metal_capture_probability_per_ligand_excitation", "First metal capture after ligand excitation", "fraction"),
            ("metal_photons_per_ligand_excitation", "Metal emission after ligand excitation", "photons per absorbed photon"),
            ("metal_photons_per_direct_metal_excitation", "Metal emission after direct excitation", "photons per absorbed photon"),
            ("ligand_to_direct_metal_yield_ratio", "Ligand-to-direct metal yield ratio", "ratio"),
        )))
        entries = info["first_metal_entry_per_ligand_excitation"]
        if entries is not None:
            lines.extend(("", "  First metal entry (per ligand excitation)"))
            _text_table(lines, ("State", "Fraction"), ((state, _quantity(value)) for state, value in entries.items()),
                        numeric=(1,))
        if info["direct_ligand_metal_pair_rates"]:
            lines.extend(("", "  Direct ligand–metal pair rates"))
            _text_table(lines, ("Transition", "Direction", "Rate / s^-1"),
                        ((f"{channel['source']} → {channel['target']}", channel["direction"],
                          _quantity(channel["rate_s_inverse"])) for channel in info["direct_ligand_metal_pair_rates"]),
                        numeric=(2,))
        terminal = info["terminal_budget_per_absorbed_photon"]["nonradiative_exit_by_kind"]
        if terminal:
            lines.extend(("", "  Terminal nonradiative exits (per absorbed photon)"))
            _text_table(lines, ("Exit kind", "Fraction"),
                        ((kind, _quantity(fraction)) for kind, fraction in terminal.items()), numeric=(1,))

    if experiment:
        _text_section(lines, "Estimates from measured inputs")
        _text_sources(lines, report, "experiment")
        for name, result in experiment.items():
            lines.extend(("", f"  {name.replace('_', ' ').capitalize()}"))
            if name == "brightness":
                _text_sources(lines, report, "brightness")
            fields = []
            for field, label, units, uncertainty in _EXPERIMENT_SUMMARIES[name]:
                if result.get(field) is not None:
                    sigma = result.get(uncertainty)
                    value = (_text_time(result[field], sigma) if units == "s"
                             else _quantity(result[field], units, sigma))
                    fields.append((label, value))
            if "status" in result:
                fields.append(("Status", result["status"].replace("_", " ")))
            _text_fields(lines, fields)
        lines.append("")
        if any(value is not None for estimator in experiment.values()
               for key, value in estimator.items() if "sigma" in key):
            _text_note(lines, "± denotes one standard uncertainty. Output uncertainties use first-order propagation.")
        if "donor_transfer" in experiment:
            _text_note(lines, "The donor lifetime contrast assumes equal background decay rates.")
        if "metal_decay" in experiment:
            _text_note(lines, "The emitter-rate estimate assumes one level with parallel first-order decay.")

    if report.get("references"):
        _text_section(lines, "References")
        for index, paper in enumerate(report["references"]):
            if index:
                lines.append("")
            scope = "Input data" if paper.get("scope") == "data" else "Method context"
            _text_note(lines, f"[{paper['id']}] {paper['citation']}.", continuation=4)
            _text_note(lines, paper["title"].rstrip(".") + ".", indent=4)
            _text_note(lines, f"{scope} · {paper['url']}", indent=4)

    plots = {
        "generated": "PNG previews and editable SVG figures",
        "matplotlib_unavailable": "Matplotlib unavailable. Install the optional plots extra to render figures.",
        "disabled": "Plotting disabled by --no-plots.",
        "no_plottable_data": "This input contains scalar estimates or lacks resolved data for plotting.",
    }
    _text_section(lines, "Output files")
    _text_note(lines, plots[report["plot_status"]])
    _text_note(lines, "CSV values retain the JSON numerics. NA marks unavailable or undefined values.")
    _text_note(lines, "See antenna.json for the full numerical result, model diagnostics and unbounded-count flags.")
    lines.append("")
    lines.extend(f"  {name}" for name in report["output_files"])
    return "\n".join(lines) + "\n"


def publish_antenna_report(output: Path, report: dict, *, plots: bool | None = None) -> None:
    """Publish text, HTML, JSON, and CSV files in a fresh result directory.

    Plots are requested explicitly with ``True``, disabled with ``False``, and
    generated when Matplotlib and plottable data are available with ``None``.
    """
    from .antenna_html import write_antenna_html
    from .antenna_tables import write_antenna_tables

    if output.exists():
        raise ValueError(f"result destination already exists: {output}")
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as work:
        staging = Path(work) / "report"
        staging.mkdir()
        tables = write_antenna_tables(staging, report)
        if "branching" in report:
            from .antenna_branching_output import write_branching_tables

            tables += write_branching_tables(staging, report["branching"])
        figures = ()
        plot_status = "disabled"
        if plots is not False:
            from .antenna_plots import write_antenna_plots

            try:
                figures = write_antenna_plots(staging, report)
                if "branching" in report:
                    from .antenna_branching_output import write_branching_plots

                    figures += write_branching_plots(staging, report["branching"])
            except ModuleNotFoundError as error:
                if error.name != "matplotlib":
                    raise
                if plots is True:
                    raise ValueError("Matplotlib is required for --plots. Install pyscf-esd[plots].") from error
                plot_status = "matplotlib_unavailable"
            else:
                plot_status = "generated" if figures else "no_plottable_data"
        report = {
            **report, "plot_status": plot_status,
            "output_files": ["report.html", "report.txt", "antenna.json", *tables, *figures],
        }
        write_antenna_html(staging, report, quantity=_quantity)
        (staging / "report.txt").write_text(format_antenna_report(report), encoding="utf-8")
        (staging / "antenna.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError(f"result destination already exists: {output}")
        staging.rename(output)
