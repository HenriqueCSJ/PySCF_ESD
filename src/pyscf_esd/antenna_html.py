"""Offline, semantic HTML presentation of a prepared antenna result.

The JSON and CSV exports remain the numerical record.  This module formats
available values only; it does not run a model or derive physical quantities.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from html import escape
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote, urlsplit


_CSS = """
:root{color-scheme:light;--ink:#182a32;--muted:#4c616b;--accent:#17666b;
--paper:#fff;--ground:#f3f5f4;--line:#d8e1df;--wash:#edf4f2;--warning:#77541a}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:1.5rem}
body{margin:0;background:var(--ground);color:var(--ink);font:17px/1.6 "Segoe UI",Arial,sans-serif}
a{color:var(--accent);text-underline-offset:.18em}a:hover{text-decoration-thickness:2px}
a:focus-visible{outline:3px solid var(--accent);outline-offset:4px}
.skip{position:absolute;left:1rem;top:-6rem;background:white;padding:.5rem 1rem;z-index:10}
.skip:focus{top:1rem}.shell{max-width:1440px;margin:auto;display:grid;grid-template-columns:220px minmax(0,1fr)}
aside{padding:3.2rem 1.4rem 2rem;align-self:start;position:sticky;top:0;max-height:100vh;overflow:auto}
.brand{font-size:.78rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
nav ol{list-style:none;margin:1.4rem 0;padding:0}nav li{margin:.15rem 0}
nav a{display:block;text-decoration:none;border-left:2px solid var(--line);padding:.4rem .7rem;font-size:.91rem}
nav a:hover{border-color:var(--accent);background:var(--wash)}
main{min-width:0;background:var(--paper);padding:3.2rem clamp(1.5rem,4vw,4.5rem) 3rem}
header{padding-bottom:2.4rem;border-bottom:2px solid var(--ink)}
.eyebrow{font-size:.8rem;letter-spacing:.1em;text-transform:uppercase;color:var(--accent);font-weight:700;margin:0 0 .8rem}
h1{font:normal clamp(2.15rem,4vw,3.5rem)/1.12 Georgia,"Times New Roman",serif;letter-spacing:-.025em;margin:0;max-width:26ch;overflow-wrap:anywhere}
.deck{font-size:1.08rem;color:var(--muted);max-width:64ch;margin:1.1rem 0 0}
.status{display:inline-block;border:1px solid var(--line);border-radius:3px;font-size:.77rem;font-weight:600;letter-spacing:.04em;padding:.2rem .55rem;margin-top:1.2rem}
section{margin-top:3rem;scroll-margin-top:1.5rem}h2{font:normal 1.9rem/1.25 Georgia,"Times New Roman",serif;margin:0 0 .8rem;letter-spacing:-.01em}
h3{font-size:1.08rem;line-height:1.35;margin:1.8rem 0 .6rem}p{margin:.65rem 0;max-width:76ch}
.muted,.note{color:var(--muted)}.note{font-size:.9rem}.refs{font-size:.87rem;margin:.8rem 0 1rem}
.metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;margin:1.5rem 0}
.metric{padding:1.05rem 1.25rem;min-width:0;background:var(--wash);border-top:2px solid var(--line)}
.metric dt{font-size:.88rem;color:var(--muted);line-height:1.4}
.metric dd{margin:.45rem 0 0;font-size:1.55rem;line-height:1.35;font-weight:600;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.metric .unit{display:block;font-size:.78rem;font-weight:400;color:var(--muted);margin-top:.3rem}
.context{background:var(--wash);border-left:3px solid var(--accent);padding:.85rem 1.15rem;margin:1.15rem 0}
.context p{margin:.3rem 0}.context strong{font-weight:600}.warning{border-color:var(--warning);background:#faf5e9}
dl.conditions{display:grid;grid-template-columns:minmax(9rem,.7fr) minmax(0,1.6fr);max-width:740px;gap:.5rem 1.5rem;font-size:.95rem}
.conditions dt{color:var(--muted)}.conditions dd{margin:0;overflow-wrap:anywhere}
.table-wrap{max-width:100%;overflow-x:auto;margin:1rem 0 1.3rem;border-bottom:1px solid var(--line)}
table{border-collapse:collapse;width:100%;font-size:.88rem;line-height:1.5;font-variant-numeric:tabular-nums}
caption{text-align:left;font-size:.94rem;font-weight:600;color:var(--ink);padding:0 0 .65rem}
th,td{padding:.65rem .75rem;vertical-align:top;text-align:left;border-bottom:1px solid var(--line)}
thead th{font-size:.8rem;font-weight:600;background:var(--wash);border-top:1px solid var(--line);border-bottom:1px solid #a6b9b4}
tbody th{font-weight:500}tbody tr:last-child>*{border-bottom:0}.num{text-align:right;white-space:nowrap}
.unit-cell{white-space:nowrap;color:var(--muted)}figure{margin:1.6rem 0;border:1px solid var(--line);padding:1rem;background:white}
figure img{display:block;max-width:100%;height:auto;margin:auto}figcaption{font-size:.88rem;color:var(--muted);line-height:1.5;margin-top:.8rem}
.figure-links{white-space:nowrap;margin-left:.5rem}.downloads{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.6rem 1.4rem;list-style:none;padding:0}
.downloads li{border-bottom:1px solid var(--line);padding:.55rem 0;min-width:0}.downloads a{overflow-wrap:anywhere;font-size:.91rem}
.filetype{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin-left:.4rem}
.bibliography{padding-left:1.5rem}.bibliography li{padding:0 0 1rem .4rem;font-size:.92rem;overflow-wrap:anywhere}
.bibliography cite{font-style:normal}.bibliography .citation{display:block;color:var(--muted);font-size:.87rem;margin-top:.2rem}
footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--line);font-size:.8rem;color:var(--muted)}
@media(max-width:900px){.shell{grid-template-columns:1fr}aside{position:static;padding:1.2rem 1.5rem .7rem;max-height:none}
nav ol{display:flex;flex-wrap:wrap;gap:.2rem .6rem;margin:.6rem 0}nav a{border:0;padding:.2rem 0;font-size:.84rem}
main{padding-top:2rem}.brand{font-size:.7rem}}
@media(max-width:560px){body{font-size:16px}main{padding:1.8rem 1.15rem 2rem}.metrics{grid-template-columns:1fr}
.metric dd{font-size:1.45rem}
.downloads{grid-template-columns:1fr}dl.conditions{grid-template-columns:1fr;gap:.1rem}.conditions dd{margin-bottom:.65rem}
figure{padding:.5rem}th,td{padding:.6rem}.deck{font-size:1rem}section{margin-top:2.3rem}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{@page{size:A4;margin:16mm}body{background:white;color:#111;font-size:10pt}.shell{display:block;max-width:none}
aside,.skip{display:none}main{padding:0}header{padding-bottom:1rem}h1{font-size:28pt}h2{font-size:19pt}h3{font-size:11pt}
section{margin-top:1.5rem}a{color:inherit}figure,.context,.metric{break-inside:avoid}figure{padding:0;border:0}
.table-wrap{overflow:visible}table{font-size:8pt}thead{display:table-header-group}tr{break-inside:avoid}
th,td{padding:.4rem}.downloads{display:block}.downloads li{padding:.25rem 0}.status{font-size:8pt}}
"""

_SCIENTIFIC_EXPONENT = re.compile(r"(?<=\d|\))e([+-]\d+)(?=\s|$)")


def _text(value) -> str:
    return escape(str(value), quote=True)


def _mapping(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _items(value) -> Sequence:
    return value if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else ()


def _local_url(value) -> str | None:
    """Allow report-relative file links, never a scheme or parent traversal."""
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    parsed = urlsplit(value)
    path = PurePosixPath(value)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or path.is_absolute() or ".." in path.parts:
        return None
    return quote(value, safe="/")


def _https_url(value) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
        return value if parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password else None
    except ValueError:
        return None


def write_antenna_html(output: Path, report: dict, *, quantity: Callable) -> None:
    """Write ``report.html`` beside its numerical and optional image exports.

    ``quantity(value, units='', sigma=None)`` is the report's existing display
    formatter.  All report-originated text is escaped.  Figures are embedded
    only if their report-relative files exist; citations accept HTTPS only.
    """
    output = Path(output)
    pl = _mapping(report.get("photoluminescence"))
    quant = _mapping(report.get("quantification"))
    alignment = _mapping(report.get("energy_alignment"))
    experiment = _mapping(report.get("experiment"))
    spectrum = _mapping(report.get("spectrum"))
    scan = _mapping(quant.get("excitation_spectrum"))
    files = [name for name in _items(report.get("output_files")) if _local_url(name)]
    for default in ("antenna.json", "report.txt"):
        if default not in files and (output / default).is_file():
            files.append(default)

    def q(value, units="", sigma=None):
        formatted = _text(quantity(value, units, sigma))
        return _SCIENTIFIC_EXPONENT.sub(lambda match: f' × 10<sup>{int(match[1])}</sup>', formatted)

    def number(row, key):
        return q(_mapping(row).get(key))

    references = []
    for item in _items(report.get("references")):
        ref = _mapping(item)
        if ref and (ref.get("title") or ref.get("citation")):
            references.append(ref)

    def sources(section):
        selected = [(i, ref) for i, ref in enumerate(references, 1) if section in _items(ref.get("sections"))]
        if not selected:
            return ""
        links = " · ".join(
            f'<a href="#reference-{i}">{_text(ref.get("citation") or ref.get("title") or i)}</a>'
            for i, ref in selected
        )
        return f'<p class="refs">References · {links}</p>'

    def table(caption, headers, rows, *, numeric=(), units=()):
        rows = list(rows)
        if not rows:
            return ""
        head = "".join(f'<th scope="col" class="{"num" if i in numeric else ""}">{_text(label)}</th>' for i, label in enumerate(headers))
        body = []
        for row in rows:
            cells = []
            for i, cell in enumerate(row):
                tag = "th" if i == 0 else "td"
                scope = ' scope="row"' if i == 0 else ""
                style = ' class="num"' if i in numeric else ' class="unit-cell"' if i in units else ""
                cells.append(f"<{tag}{scope}{style}>{cell}</{tag}>")
            body.append("<tr>" + "".join(cells) + "</tr>")
        return f'<div class="table-wrap" tabindex="0" role="region" aria-label="{_text(caption)}"><table><caption>{_text(caption)}</caption><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'

    used_images = set()

    def figure(stem, caption, alt):
        names = [name for name in files if PurePosixPath(name).stem == stem
                 and PurePosixPath(name).suffix.lower() in (".png", ".svg") and (output / name).is_file()]
        if not names:
            return ""
        names.sort(key=lambda name: PurePosixPath(name).suffix.lower() != ".png")
        used_images.update(names)
        links = " · ".join(f'<a href="{_local_url(name)}">{_text(PurePosixPath(name).suffix[1:].upper())}</a>' for name in names)
        return (f'<figure><img src="{_local_url(names[0])}" alt="{_text(alt)}" loading="lazy">'
                f'<figcaption>{_text(caption)} <span class="figure-links">{links}</span></figcaption></figure>')

    sections = []

    def section(key, title, content):
        if content:
            sections.append((key, title, content))

    metrics = []

    def metric(label, value, unit, *, sigma=None):
        if value is not None:
            metrics.append(f'<div class="metric"><dt>{_text(label)}</dt><dd>{q(value, sigma=sigma)}<span class="unit">{_text(unit)}</span></dd></div>')

    screened_levels = [level for level in map(_mapping, _items(alignment.get("levels"))) if level.get("latva_status")]
    if len(screened_levels) == 1:
        level = screened_levels[0]
        metric(f'Ligand triplet − {level["state"]}', level.get("gap_cm_inverse"), "cm⁻¹")
        metric("Latva empirical threshold", alignment.get("latva_threshold_cm_inverse"), "cm⁻¹")
        metric(f'{level["state"]} energy', level.get("energy_cm_inverse"), "cm⁻¹")
    metric("Ligand triplet energy", alignment.get("ligand_triplet_cm_inverse"), "cm⁻¹")
    metric("First metal capture", quant.get("metal_capture_probability_per_ligand_excitation"), "fraction per ligand excitation")
    metric("Metal emission after ligand excitation", quant.get("metal_photons_per_ligand_excitation"), "photons per ligand excitation")
    metric("Metal emission after direct excitation", quant.get("metal_photons_per_direct_metal_excitation"), "photons per direct metal excitation")
    if not quant:
        metric("Prepared-network emission" if "branching" in report else "Total model emission",
               pl.get("total_photons_per_initial_excitation"), "photons per initial excitation")
    transfer = _mapping(experiment.get("donor_transfer"))
    metric("Transfer rate from matched lifetimes", transfer.get("contrast_rate_s"), "s⁻¹", sigma=transfer.get("rate_sigma_s"))
    metric("Donor lifetime with acceptor", transfer.get("paired_lifetime_s"), "s", sigma=transfer.get("paired_sigma_s"))
    decay = _mapping(experiment.get("metal_decay"))
    metric("Observed emitter lifetime", decay.get("lifetime_s"), "s", sigma=decay.get("lifetime_sigma_s"))
    measured_brightness = _mapping(experiment.get("brightness"))
    metric("Measured-input metal brightness", measured_brightness.get("brightness_l_mol_inverse_cm_inverse"), "L mol⁻¹ cm⁻¹", sigma=measured_brightness.get("brightness_sigma_l_mol_inverse_cm_inverse"))
    overview = '<dl class="metrics">' + "".join(metrics) + "</dl>" if metrics else ""
    if alignment.get("interpretation"):
        overview += f'<div class="context"><p>{_text(alignment["interpretation"])}</p>{sources("energy_alignment")}</div>'
    conditions = _mapping(report.get("conditions"))
    if conditions:
        overview += '<h3>Sample and calculation conditions</h3><dl class="conditions">' + "".join(f'<dt>{_text(str(key).replace("_", " "))}</dt><dd>{_text(value)}</dd>' for key, value in conditions.items()) + '</dl>'
    branching = report.get("branching")
    if branching:
        from .antenna_branching_output import branching_headline, branching_rows

        overview = '<div class="context"><h3>Transfer branching</h3><p>' + _text(
            branching_headline(branching)
        ) + "</p></div>" + overview
    section("overview", "Results at a glance", overview)
    if branching:
        content = ("<p>Branching results describe the fitted scenario. General population and "
                   "emission sections describe the prepared input network.</p>")
        content += table("Branching estimates and inputs", ("Quantity", "Value"),
                        ((_text(label), _text(value))
                         for label, value in branching_rows(branching, quantity)))
        if branching["reasons"]:
            content += "<ul>" + "".join(f"<li>{_text(r)}</li>" for r in branching["reasons"]) + "</ul>"
        content += figure("branching-traces", "Measured traces, branch predictions and fit residuals.",
                          "Measured and fitted optical traces, emitting-state contributions and residuals by channel.")
        content += figure("branching-profile", "Sensitivity of the branch fraction to the supplied data and assumptions.",
                          "Normalized fit error versus direct fraction and, when varied, feeding yield.")
        content += table("Comparison by trace and time window", ("Trace", "Model", "Window", "Samples", "NRMSE"),
                         ((_text(name), _text(model.replace("_", " ")), _text(window),
                           _text(score["n"]), f"{score['nrmse']:.2%}")
                          for name, trace in branching["traces"].items()
                          for model, scores in trace["scores"].items() for window, score in scores.items()),
                         numeric=(3, 4))
        section("branching", "Transfer branching", content + sources("branching"))

    if alignment:
        text = []
        if alignment.get("ion"):
            text.append(f'Metal ion: <strong>{_text(alignment["ion"])}</strong>.')
        if alignment.get("ligand_triplet_cm_inverse") is not None:
            text.append(f'{_text(alignment.get("ligand_triplet_label") or "Ligand triplet")}: {q(alignment["ligand_triplet_cm_inverse"], "cm⁻¹")}.')
        if alignment.get("energy_reference"):
            text.append(f'Energy reference: {_text(alignment["energy_reference"])}.')
        content = '<p>' + " ".join(text) + '</p>' if text else ""
        content += figure("antenna_energy_alignment", "Supplied ligand and metal levels on the declared common energy reference.", "Energy alignment of the supplied ligand triplet and metal states, with energy in inverse centimetres.")
        content += table("Ligand-to-metal energy alignment", ("Metal state", "Level / cm⁻¹", "Triplet − level / cm⁻¹", "Triplet − level / eV", "Forward energy order", "Latva screen"),
                         ((_text(row.get("state", "NA")), number(row, "energy_cm_inverse"), number(row, "gap_cm_inverse"), number(row, "gap_ev"), _text(row.get("forward_energy_order") or "NA").replace("_", " "), _text(row.get("latva_status") or "Not applicable").replace("_", " ")) for row in map(_mapping, _items(alignment.get("levels")))), numeric=(1, 2, 3))
        if alignment.get("latva_threshold_cm_inverse") is not None:
            content += f'<p class="note">The Latva reference at {q(alignment["latva_threshold_cm_inverse"], "cm⁻¹")} screens for gaps associated with back-transfer in Tb(III) chelates.</p>'
        content += sources("energy_alignment")
        section("energy_alignment", "Energy alignment", content)

    if quant:
        content = table("Excitation-specific antenna observables", ("Observable", "Value", "Basis / unit"),
            ((_text(label), number(quant, key), _text(unit)) for key, label, unit in (
                ("metal_capture_probability_per_ligand_excitation", "First metal capture", "fraction per ligand excitation"),
                ("metal_photons_per_ligand_excitation", "Metal emission after ligand excitation", "photons per ligand excitation"),
                ("metal_photons_per_direct_metal_excitation", "Metal emission after direct excitation", "photons per direct metal excitation"),
                ("ligand_to_direct_metal_yield_ratio", "Ligand-to-direct metal yield ratio", "ratio of photon yields"),
                ("metal_photons_per_absorbed_photon", "Metal emission in the supplied preparation", "photons per absorbed photon"),
                ("ligand_photons_per_absorbed_photon", "Ligand emission in the supplied preparation", "photons per absorbed photon"),
            ) if key in quant), numeric=(1,))
        content += '<p class="note">First capture counts entry into the metal group once. Gross transfer events may include repeated forward and back transfer. The ligand-to-direct yield ratio depends on the specified direct-metal preparation.</p>'
        pairs = _items(quant.get("direct_ligand_metal_pair_rates"))
        content += table("Direction-specific ligand–metal rates", ("From", "To", "Direction", "Rate / s⁻¹"),
                         ((_text(row.get("source", "NA")), _text(row.get("target") or "External sink"), _text(row.get("direction", "NA")), number(row, "rate_s_inverse")) for row in map(_mapping, pairs)), numeric=(3,))
        entries = _mapping(quant.get("first_metal_entry_per_ligand_excitation"))
        content += table("First metal entry by state", ("Metal state", "Probability per ligand excitation"), ((_text(state), q(value)) for state, value in entries.items()), numeric=(1,))
        budget = _mapping(quant.get("terminal_budget_per_absorbed_photon"))
        budget_rows = [(_text(label), q(budget[key])) for key, label in (("initially_terminal", "Initially in terminal states"), ("radiative_exit", "Terminal radiative exit"), ("remaining_or_trapped", "Remaining or trapped")) if key in budget]
        budget_rows += [(_text(f"Terminal nonradiative exit: {kind}"), q(value)) for kind, value in _mapping(budget.get("nonradiative_exit_by_kind")).items()]
        content += table("Terminal population budget", ("Destination", "Fraction per absorbed photon"), budget_rows, numeric=(1,))
        content += figure("antenna_transfer", "Prepared ligand–metal transfer and population accounting.", "Prepared ligand-to-metal and metal-to-ligand transfer quantities with their declared units and excitation basis.")
        content += sources("transfer")
        section("transfer", "Transfer and antenna action", content)

    if pl or spectrum:
        content = ""
        if pl.get("unbounded_event_counts"):
            content += '<div class="context warning"><p><strong>Unbounded event counts.</strong> A finite integration window is needed to report bounded integrated counts for the affected processes. Unavailable values are marked NA.</p></div>'
        content += table("Integrated emission", ("Observable", "Value", "Basis / unit"),
                         ((_text(label), number(pl, key), "photons per initial excitation") for key, label in (("total_photons_per_initial_excitation", "Total emission"), ("resolved_photons_per_initial_excitation", "Emission assigned to resolved lines")) if key in pl), numeric=(1,))
        content += figure("antenna_emission", "Resolved photon lines and, when supplied, the area-normalized broadened emission profile. Absolute yields use the report integration window.", "Resolved emission and any supplied broadened profile as a function of photon wavenumber in inverse centimetres, with absolute photon yields per initial excitation.")
        content += table("Resolved radiative lines", ("Upper state", "Lower state", "Band", "Vacuum wavelength / nm", "Rate / s⁻¹", "Photons per initial excitation"),
                         ((_text(row.get("source", "NA")), _text(row.get("target") or "External sink"), _text(row.get("photon_band") or "Unassigned"), number(row, "vacuum_wavelength_nm"), number(row, "rate_s_inverse"), number(row, "photons_per_initial_excitation")) for row in map(_mapping, _items(pl.get("lines")))), numeric=(3, 4, 5))
        if spectrum:
            content += table("Broadening and sampled area", ("Observable", "Value", "Basis / unit"),
                             ((_text(label), number(spectrum, key), _text(unit)) for key, label, unit in (("gaussian_sigma_cm_inverse", "Gaussian standard deviation", "cm⁻¹"), ("sampled_photons_per_initial_excitation", "Sampled spectral area", "photons per initial excitation"), ("sampled_area_to_resolved_yield_ratio", "Sampled area / resolved yield", "ratio")) if key in spectrum), numeric=(1,))
        content += sources("emission")
        section("emission", "Emission", content)

    if "states" in report:
        horizon = report.get("integrated_horizon_s")
        content = f'<p>Integration window: <strong>{"all time" if horizon is None else q(horizon, "s")}</strong>.</p>'
        initial = _mapping(report.get("initial_population"))
        content += table("Initial excitation preparation", ("State", "Population per absorbed photon"), ((_text(state), q(value)) for state, value in initial.items()), numeric=(1,))
        content += figure("antenna_populations", "Prepared state populations at the supplied observation times.", "State populations per initial excitation versus time in seconds, on the time scale explicitly marked in the plot.")
        content += figure("antenna_photon_flux", "Prepared emission flux at the supplied observation times.", "Total and available band photon fluxes in photons per second per initial excitation versus time in seconds.")
        content += table("State exit rates and single-visit lifetimes", ("State", "Single-visit lifetime / s", "Total exit / s⁻¹", "Radiative exit / s⁻¹", "Nonradiative exit / s⁻¹"),
                         ((_text(state), number(row, "single_visit_lifetime_s"), number(row, "total_exit_rate_s_inverse"), number(row, "radiative_exit_rate_s_inverse"), number(row, "nonradiative_exit_rate_s_inverse")) for state, row in _mapping(report.get("state_decay")).items()), numeric=(1, 2, 3, 4))
        content += '<p class="note">Single-visit lifetime describes one residence in a state. Nonradiative state exits include internal transfer and relaxation; they are not all terminal losses.</p>' + sources("kinetics")
        section("kinetics", "Population and decay kinetics", content)

    if scan:
        content = '<p>Metal photon brightness combines absorption and the resulting metal photon yield at each supplied excitation wavelength. Its unit is L mol⁻¹ cm⁻¹; it is distinct from quantum yield.</p>'
        content += figure("antenna_excitation", "Excitation action spectrum from the supplied absorption curves and prepared metal yields.", "Metal photon brightness in litres per mole per centimetre versus excitation wavelength in nanometres, including available excitation-group contributions.")
        waves = _items(scan.get("wavelength_nm"))
        absorption = _items(scan.get("molar_absorptivity_l_mol_inverse_cm_inverse"))
        yields = _items(scan.get("metal_photons_per_absorbed_photon"))
        bright = _items(scan.get("metal_brightness_l_mol_inverse_cm_inverse"))
        if waves:
            content += table("Supplied excitation grid and action spectrum", ("Excitation / nm", "Molar absorptivity / L mol⁻¹ cm⁻¹", "Metal photons per absorbed photon", "Brightness / L mol⁻¹ cm⁻¹"),
                             ((q(wave), q(absorption[i] if i < len(absorption) else None), q(yields[i] if i < len(yields) else None), q(bright[i] if i < len(bright) else None)) for i, wave in enumerate(waves)), numeric=(0, 1, 2, 3))
        content += sources("brightness")
        section("brightness", "Excitation and brightness", content)

    if experiment:
        from .antenna_reporting import _EXPERIMENT_SUMMARIES

        content = '<p>These estimates use the measured inputs supplied with this report. They are separate from the population-network calculation.</p>'
        for name, result in experiment.items():
            result = _mapping(result)
            fields = _EXPERIMENT_SUMMARIES.get(name, ())
            if not fields:
                continue
            content += '<h3>' + _text(str(name).replace("_", " ").capitalize()) + '</h3>'
            content += table(str(name).replace("_", " ").capitalize() + " from measured inputs", ("Observable", "Estimate", "Unit / basis"),
                             ((_text(label), q(result.get(field), sigma=result.get(uncertainty) if uncertainty else None), _text(unit)) for field, label, unit, uncertainty in fields if result.get(field) is not None), numeric=(1,))
            if result.get("status"):
                content += '<p class="note">Status: ' + _text(result["status"]).replace("_", " ") + '.</p>'
        if any("sigma" in str(key) and value is not None for result in experiment.values() for key, value in _mapping(result).items()):
            content += '<p class="note">± denotes one standard uncertainty. Output uncertainties use first-order propagation.</p>'
        if "donor_transfer" in experiment:
            content += '<p class="note">The matched donor-lifetime contrast assumes equal background decay rates in the paired and reference samples.</p>'
        if "metal_decay" in experiment:
            content += '<p class="note">Emitter rates assume one level with parallel first-order decay.</p>'
        content += sources("experiment")
        section("experiment", "Estimates from measured inputs", content)

    # Preserve any extra exact image export supplied by the plot producer.
    extra = []
    for name in files:
        stem = PurePosixPath(name).stem
        if name not in used_images and PurePosixPath(name).suffix.lower() in (".png", ".svg"):
            rendered = figure(stem, stem.replace("antenna_", "").replace("_", " ").capitalize() + ". Exact generated plot export.", stem.replace("_", " ") + "; consult the plotted axis labels for units.")
            if rendered:
                extra.append(rendered)
    section("additional_figures", "Additional prepared figures", "".join(extra))

    downloads = []
    for name in files:
        if PurePosixPath(name).suffix.lower() in (".csv", ".json", ".txt", ".svg", ".png"):
            downloads.append(f'<li><a href="{_local_url(name)}" download>{_text(name)}</a><span class="filetype">{_text(PurePosixPath(name).suffix[1:])}</span></li>')
    data = '<p>The JSON retains the complete numerical result and diagnostics. CSV files retain the exported numerical values; displayed values use the text-report formatter. NA means unavailable or undefined, never zero.</p>'
    if downloads:
        data += '<ul class="downloads">' + "".join(downloads) + '</ul>'
    status_text = {"matplotlib_unavailable": "Matplotlib was unavailable; no plot previews were generated.", "disabled": "Plot generation was disabled.", "no_plottable_data": "No plottable resolved data were available."}.get(report.get("plot_status"))
    if status_text:
        data += '<p class="note">' + status_text + '</p>'
    data += sources("data")
    section("data", "Data and downloads", data)

    if references:
        entries = []
        for i, ref in enumerate(references, 1):
            title = _text(ref.get("title") or ref.get("id") or f"Reference {i}")
            url = _https_url(ref.get("url"))
            title = f'<a href="{_text(url)}" rel="noopener noreferrer">{title}</a>' if url else title
            citation = f'<span class="citation">{_text(ref["citation"])}</span>' if ref.get("citation") else ""
            role = {"method": "Method precedent.", "data": "Data source."}.get(ref.get("scope"), "")
            role = f'<span class="citation">{role}</span>' if role else ""
            entries.append(f'<li id="reference-{i}"><cite>{title}</cite>{citation}{role}</li>')
        section("references", "Bibliography", '<ol class="bibliography">' + "".join(entries) + '</ol>')

    navigation = "".join(f'<li><a href="#{key}">{_text(title)}</a></li>' for key, title, _ in sections)
    body = "".join(f'<section id="{key}" aria-labelledby="heading-{key}"><h2 id="heading-{key}">{_text(title)}</h2>{content}</section>' for key, title, content in sections)
    sample = _text(conditions.get("sample") or "Antenna photophysics")
    subtitle = " · ".join(_text(conditions[key]) for key in ("data_basis", "solvent") if conditions.get(key))
    deck = f'<p class="deck">{subtitle}</p>' if subtitle else ""
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta name="description" content="Offline report of prepared antenna photophysics, energy alignment, emission, kinetics and measured-input estimates.">'
            '<link rel="icon" href="data:,"><title>' + sample + ' · PySCF ESD</title><style>' + _CSS + '</style></head><body>'
            '<a class="skip" href="#main">Skip to results</a><div class="shell"><aside><div class="brand">PySCF ESD</div>'
            '<nav aria-label="Report sections"><ol>' + navigation + '</ol></nav></aside><main id="main">'
            '<header><p class="eyebrow">PySCF ESD · Antenna photophysics</p><h1>' + sample + '</h1>' + deck +
            '<span class="status">Working report</span></header>' + body +
            '<footer>PySCF ESD · Offline HTML report</footer>'
            '</main></div></body></html>\n')
    (output / "report.html").write_text(html, encoding="utf-8")
