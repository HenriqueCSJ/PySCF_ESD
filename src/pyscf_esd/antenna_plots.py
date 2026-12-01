"""Headless working plots of prepared antenna report arrays.

These exports retain the report's absolute values and supplied sampling. They
are working quantitative plots, not a publication-approval workflow.
"""

from pathlib import Path
import re
from textwrap import fill

import numpy as np


def _vector(values, name, *, missing=False):
    """Keep unavailable observations as gaps, never as zero-valued samples."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or np.any(np.isinf(array)) or (not missing and np.any(np.isnan(array))):
        raise ValueError(f"{name} must be a one-dimensional finite array")
    return array


def _curve(values, axis, name):
    curve = _vector(values, name, missing=True)
    if curve.shape != axis.shape:
        raise ValueError(f"{name} must match its plot axis")
    return curve


_COLORS = ("#236080", "#AE5429", "#57715B", "#805D87", "#997B23", "#4C7882", "#454545")
_DASHES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1)), (0, (1, 1)))
_MARKERS = ("o", "s", "^", "D", "v", "P", "X")


def _encoding(index):
    # Every series differs in both color and stroke in a grayscale export.
    return {"color": _COLORS[index % len(_COLORS)],
            "linestyle": _DASHES[index % len(_DASHES)]}


def _draw_curve(axes, axis, values, label, **kwargs):
    # A lone available value must remain visible without inventing a curve.
    marker = "o" if np.count_nonzero(np.isfinite(values)) == 1 else None
    style = {"linewidth": 1.9, "solid_capstyle": "round", **kwargs}
    axes.plot(axis, values, label=fill(label, width=36), marker=marker, markersize=4.5, **style)


def _time_axis(axes, times):
    positive = times[times > 0]
    if positive.size and positive.max() / positive.min() >= 1000:
        axes.set_xscale("symlog", linthresh=float(positive.min()), linscale=1)
        axes.set_xlabel("Time (s, symmetric log scale)")
    else:
        axes.set_xlabel("Time (s, linear scale)")
    if times.size > 1 and times.max() > times.min():
        axes.set_xlim(float(times.min()), float(times.max()))
    axes.set_ylim(bottom=0)


def _style(axes):
    axes.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        axes.spines[side].set_color("#75808A")
        axes.spines[side].set_linewidth(0.7)
    axes.grid(False)
    axes.tick_params(axis="both", which="major", length=3.5, width=0.7, pad=5, color="#75808A")
    axes.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
    axes.margins(x=0.025, y=0.10)
    axes.set_axisbelow(True)


def _series_key(axes, csv_file):
    handles, labels = axes.get_legend_handles_labels()
    if 1 < len(labels) <= 8:
        # The key has its own margin; it can never obscure a measured curve.
        axes.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(1.025, 1.02),
                    borderaxespad=0, handlelength=2.6, labelspacing=0.7, handletextpad=0.7)
        axes.figure.subplots_adjust(right=0.70)
    elif len(labels) > 8:
        axes.text(0.99, 0.98, f"{len(labels)} series · labels in {csv_file}",
                  transform=axes.transAxes, ha="right", va="top", fontsize=8,
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9})


def _horizon(report):
    horizon = report.get("integrated_horizon_s")
    return "all time" if horizon is None else f"0 to {horizon:g} s"


def _reference_lines(report, sections, reference_ids=()):
    """Compact bibliographic keys, keeping DOI tokens intact and readable."""
    lines = []
    for reference in report.get("references", []):
        if not (set(reference.get("sections", [])) & set(sections)
                or reference.get("id") in reference_ids):
            continue
        citation = " ".join(str(reference.get("citation") or reference.get("title") or "").split())
        url = str(reference.get("url", ""))
        doi = re.search(r"10\.\d{4,9}/[^\s<>]+", url or citation)
        if doi is None:
            doi = re.search(r"10\.\d{4,9}/[^\s<>]+", citation)
        # The complete citation remains in the report; a plot needs a short key.
        author = citation.split(";")[0].split(",")[0].strip()
        year = re.search(r"\b(?:19|20)\d{2}\b", citation)
        short = author if author and len(author) <= 36 else str(reference.get("id", "Reference"))
        if year and year.group() not in short:
            short += f" ({year.group()})"
        if doi:
            short += f" · doi:{doi.group().rstrip('.,;')}"
        elif reference.get("id") and str(reference["id"]) != short:
            short += f" [{reference['id']}]"
        if short and short not in lines:
            lines.append(short)
    return lines


def _tb_5d4(alignment, level):
    ion = re.sub(r"[^a-z0-9]", "", str(alignment.get("ion", "")).lower())
    state = str(level.get("state", "")).translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789"))
    state = re.sub(r"[^a-z0-9]", "", state.lower())
    return ion in {"tbiii", "tb3", "tb3plus"} and state == "5d4"


def write_antenna_plots(output: Path, report: dict) -> tuple[str, ...]:
    """Export available arrays as PNG and editable SVG; return relative names.

    ``output`` is an existing result directory. Matplotlib is imported only
    when an array-backed chart is available; its absence raises
    ``ModuleNotFoundError``. A Figure with an Agg canvas avoids changing the
    caller's backend. SVG retains live text. No values are normalized, shifted,
    interpolated onto a new grid, or reconstructed from scalar estimates.

    Time is in seconds, population is per initial excitation, photon flux is
    in photons s^-1 per initial excitation, emission sticks are integrated
    photons per initial excitation, broadened emission is photon density per
    cm^-1 per initial excitation, and brightness is in L mol^-1 cm^-1.
    """
    output = Path(output)
    times = _vector(report.get("times_s", []), "times_s")
    if np.any(times < 0):
        raise ValueError("times_s must be nonnegative")
    order = np.argsort(times, kind="stable")
    times = times[order]
    states = report.get("states", [])
    populations = np.asarray(report.get("populations", []), dtype=float)
    has_populations = bool(times.size and len(states))
    if has_populations and (populations.shape != (times.size, len(states))
                            or not np.all(np.isfinite(populations))):
        raise ValueError("populations must be finite with one row per time and one column per state")

    luminescence = report.get("photoluminescence", {})
    lines = luminescence.get("lines", [])
    has_radiation = bool(lines or luminescence.get("band_photon_flux_s_inverse")
                         or any(row.get("kind") == "radiative" for row in report.get("transitions", [])))
    fluxes = []
    if times.size and has_radiation:
        if "total_photon_flux_s_inverse" in luminescence:
            fluxes.append(("Total", _curve(luminescence["total_photon_flux_s_inverse"], times,
                                          "total photon flux")[order]))
        for band, values in luminescence.get("band_photon_flux_s_inverse", {}).items():
            fluxes.append((str(band), _curve(values, times, f"{band} photon flux")[order]))
        for line in lines:
            if line.get("photon_band") is None and "photon_flux_s_inverse" in line:
                wave = line["vacuum_wavelength_nm"]
                label = f"{line['source']} → {line['target'] or 'sink'} ({wave:.2f} nm)"
                fluxes.append((label, _curve(line["photon_flux_s_inverse"], times, label)[order]))
        fluxes = [(label, values) for label, values in fluxes if np.any(np.isfinite(values))]
        if (len(fluxes) == 2 and fluxes[0][0] == "Total"
                and np.array_equal(fluxes[0][1], fluxes[1][1], equal_nan=True)):
            fluxes.pop()

    finite_lines = [line for line in lines if line.get("photons_per_initial_excitation") is not None]
    spectrum = report.get("spectrum", {})
    emission_axis = _vector(spectrum.get("wavenumbers_cm_inverse", []), "emission wavenumbers")
    density = (_curve(spectrum["photon_density_per_cm_inverse_per_initial_excitation"], emission_axis,
                      "emission photon density") if emission_axis.size else np.empty(0))
    has_density = bool(emission_axis.size and np.any(np.isfinite(density)))

    excitation = report.get("quantification", {}).get("excitation_spectrum", {})
    excitation_axis = _vector(excitation.get("wavelength_nm", []), "excitation wavelengths")
    brightness = []
    if excitation_axis.size:
        if "metal_brightness_l_mol_inverse_cm_inverse" in excitation:
            brightness.append(("Total", _curve(excitation["metal_brightness_l_mol_inverse_cm_inverse"],
                                               excitation_axis, "metal brightness")))
        contributions = excitation.get("metal_brightness_contributions_l_mol_inverse_cm_inverse", {})
        for label, values in contributions.items():
            brightness.append((str(label).replace("_", " "), _curve(values, excitation_axis, label)))
        brightness = [(label, values) for label, values in brightness if np.any(np.isfinite(values))]
        if any(np.any(np.isfinite(values) & (values != 0)) for _, values in brightness):
            brightness = [(label, values) for label, values in brightness
                          if label == "Total" or np.any(np.isfinite(values) & (values != 0))]

    alignment = report.get("energy_alignment") or {}
    levels = alignment.get("levels", [])
    has_alignment = bool(levels and alignment.get("ligand_triplet_cm_inverse") is not None)
    if has_alignment:
        _vector([alignment["ligand_triplet_cm_inverse"]], "ligand triplet energy")
        for key in ("energy_cm_inverse", "gap_cm_inverse", "gap_ev"):
            _vector([level[key] for level in levels], key)

    if not any((has_populations, fluxes, finite_lines, has_density, brightness, has_alignment)):
        return ()

    # Import lazily and leave the application's selected Matplotlib backend alone.
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    files = []

    def figure(title, *, rows=1, sections=(), notes=(), reference_ids=(), height=None, panel_titles=False):
        references = _reference_lines(report, sections, reference_ids)
        footer = [fill(str(note), width=104, break_long_words=False, break_on_hyphens=False)
                  for note in notes if note]
        footer.extend(fill(reference, width=104, break_long_words=False, break_on_hyphens=False)
                      for reference in references)
        footer_text = "\n".join(footer)
        footer_lines = len(footer_text.splitlines())
        base_height = height or (5.0 if rows == 1 else 7.6)
        footer_height = 0.18 + 0.14 * footer_lines
        canvas = Figure(figsize=(8.6, base_height + footer_height), facecolor="white")
        FigureCanvasAgg(canvas)
        canvas.subplots_adjust(left=0.14, right=0.97, top=1 - (1.22 if panel_titles else 0.95) / canvas.get_figheight(),
                               bottom=(0.65 + footer_height) / canvas.get_figheight(), hspace=0.48)
        canvas.text(0.14, 1 - 0.26 / canvas.get_figheight(), title, ha="left", va="top",
                    fontsize=14, fontweight="bold", color="#202B33")
        case = report.get("conditions", {}).get("sample")
        if case is not None and str(case).strip():
            canvas.text(0.14, 1 - 0.58 / canvas.get_figheight(), fill(str(case), width=91),
                        ha="left", va="top", fontsize=9, color="#53616B")
        if footer:
            canvas.text(0.14, 0.08 / canvas.get_figheight(), footer_text,
                        ha="left", va="bottom", fontsize=8, linespacing=1.45, color="#48545D")
        return canvas

    def save(canvas, stem):
        try:
            for extension in ("png", "svg"):
                filename = f"{stem}.{extension}"
                canvas.savefig(output / filename, dpi=220)
                files.append(filename)
        finally:
            canvas.clear()

    with rc_context({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                     "text.color": "#202B33", "axes.labelcolor": "#202B33",
                     "xtick.color": "#37454F", "ytick.color": "#37454F",
                     "axes.titlesize": 11, "axes.titlepad": 12, "axes.labelsize": 10,
                     "axes.labelpad": 9, "legend.fontsize": 8.5,
                     "savefig.facecolor": "white"}):
        if has_populations:
            canvas = figure("Population kinetics", sections=("kinetics", "transfer", "data"))
            axes = canvas.subplots()
            for index, state in enumerate(states):
                _draw_curve(axes, times, populations[order, index], str(state), **_encoding(index))
            _style(axes)
            _time_axis(axes, times)
            axes.set_ylabel("Population per initial excitation")
            _series_key(axes, "antenna_time_populations.csv")
            save(canvas, "antenna_populations")

        if fluxes:
            canvas = figure("Emission kinetics", sections=("kinetics", "emission", "transfer", "data"))
            axes = canvas.subplots()
            for index, (label, values) in enumerate(fluxes):
                style = _encoding(index)
                if label == "Total":
                    style.update(color="#252D33", linewidth=2.4, zorder=3)
                _draw_curve(axes, times, values, label, **style)
            _style(axes)
            _time_axis(axes, times)
            axes.set_ylabel("Photon flux\n(photons s$^{-1}$ per initial excitation)")
            _series_key(axes, "antenna_time_traces.csv")
            save(canvas, "antenna_photon_flux")

        if finite_lines or has_density:
            canvas = figure("Emission spectrum", rows=2 if finite_lines and has_density else 1,
                            sections=("emission", "data"), panel_titles=True)
            panels = np.atleast_1d(canvas.subplots(2 if finite_lines and has_density else 1, 1, sharex=True))
            if finite_lines:
                axes = panels[0]
                bands = {line.get("photon_band") for line in finite_lines}
                show_bands = 1 < len(bands) <= 8
                groups = {}
                for line in finite_lines:
                    wave = float(line["photon_wavenumber_cm_inverse"])
                    photons = float(line["photons_per_initial_excitation"])
                    if not np.isfinite(wave) or not np.isfinite(photons):
                        raise ValueError("emission line coordinates and counts must be finite")
                    label = (line.get("photon_band") or "Unassigned band") if show_bands else "Resolved lines"
                    groups.setdefault(label, []).append((wave, photons))
                for index, (label, points) in enumerate(groups.items()):
                    wave, photons = np.asarray(points).T
                    style = _encoding(index)
                    axes.plot(wave, photons, linestyle="none", marker=_MARKERS[index % len(_MARKERS)],
                              color=style["color"], markersize=4.8, label=fill(label, width=36))
                    axes.vlines(wave, 0, photons, colors=style["color"], linestyles=style["linestyle"], linewidth=1.7)
                axes.set_ylabel("Integrated photons\nper initial excitation")
                axes.set_title(f"Resolved lines · {_horizon(report)}", loc="left", fontweight="normal")
                _series_key(axes, "antenna_resolved_lines.csv")
                if len(finite_lines) != len(lines):
                    axes.text(0.01, 0.98, "Finite integration horizon needed for unbounded lines",
                              transform=axes.transAxes, va="top", fontsize=8)
            if has_density:
                axes = panels[-1]
                _draw_curve(axes, emission_axis, density, "Prepared broadened profile", **_encoding(0))
                axes.set_ylabel("Photon density\nper cm$^{-1}$ per initial excitation")
                width = spectrum.get("gaussian_sigma_cm_inverse")
                note = "" if width is None else f" · Gaussian σ = {width:g} cm⁻¹"
                axes.set_title(f"Broadened profile · {_horizon(report)}{note}", loc="left", fontsize=10)
            for axes in panels:
                _style(axes)
                axes.set_ylim(bottom=0)
            panels[-1].set_xlabel("Photon wavenumber (cm$^{-1}$)")
            save(canvas, "antenna_emission")

        if brightness:
            gate = "" if report.get("integrated_horizon_s") is None else f" · {_horizon(report)}"
            canvas = figure(f"Excitation action spectrum{gate}", sections=("brightness", "data"))
            axes = canvas.subplots()
            for index, (label, values) in enumerate(brightness):
                style = _encoding(index)
                if label == "Total" and len(brightness) > 1:
                    style.update(color="#252D33", linestyle="-", linewidth=2.5, zorder=3)
                _draw_curve(axes, excitation_axis, values, label, **style)
            _style(axes)
            axes.set_ylim(bottom=0)
            axes.set_xlabel("Excitation wavelength (nm)")
            axes.set_ylabel("Metal photon brightness (L mol$^{-1}$ cm$^{-1}$)")
            _series_key(axes, "antenna_brightness.csv")
            save(canvas, "antenna_excitation")

        if has_alignment:
            scoped = [index for index, level in enumerate(levels) if _tb_5d4(alignment, level)]
            notes = ["Positive ΔE places the ligand triplet above the metal level. Negative ΔE places it below.",
                     "Transfer rates and yields also depend on coupling, overlap and competing decay."]
            if scoped:
                notes.append("Latva's 1850 cm⁻¹ criterion applies here only to the Tb(III) ⁵D₄ gap.")
            canvas = figure(f"Energy alignment · {alignment.get('ion', 'metal')}",
                            sections=("energy_alignment", "data"), notes=notes,
                            reference_ids=alignment.get("reference_ids", []),
                            height=max(3.6, 2.75 + 0.70 * len(levels)))
            # A dedicated label margin accommodates state identity and absolute energy.
            canvas.subplots_adjust(left=0.25, top=1 - 1.30 / canvas.get_figheight())
            triplet = alignment["ligand_triplet_cm_inverse"]
            ligand = str(alignment.get("ligand_triplet_label", "Ligand triplet"))
            energy_reference = str(alignment.get("energy_reference", "supplied energy reference"))
            canvas.text(0.14, 1 - 0.78 / canvas.get_figheight(),
                        fill(f"{ligand} = {triplet:,.0f} cm⁻¹ · {energy_reference}",
                             width=95, break_long_words=False),
                        ha="left", va="top", fontsize=9, color="#53616B")
            axes = canvas.subplots()
            gaps = np.asarray([level["gap_cm_inverse"] for level in levels], dtype=float)
            threshold = float(alignment.get("latva_threshold_cm_inverse") or 1850.0) if scoped else None
            if scoped and not np.isfinite(threshold):
                raise ValueError("Latva threshold must be finite")
            extent = np.r_[gaps, 0.0, [threshold] if scoped else []]
            span = max(float(np.ptp(extent)), 1000.0)
            axes.set_xlim(float(extent.min()) - 0.20 * span, float(extent.max()) + 0.32 * span)
            axes.axvline(0, color="#626E77", linewidth=1.0, zorder=1)
            labels = []
            for index, level in enumerate(levels):
                gap = float(level["gap_cm_inverse"])
                positive = gap >= 0
                color = "#236080" if positive else "#AE5429"
                axes.plot([0, gap], [index, index], color=color, linewidth=2.0,
                          linestyle="-" if positive else "--", zorder=2)
                axes.plot(gap, index, marker="o" if positive else "s", color=color,
                          markersize=6.5, markerfacecolor=color if positive else "white",
                          markeredgewidth=1.5, zorder=3)
                axes.annotate(f"{gap:+,.0f}", (gap, index),
                              xytext=(0, 10), textcoords="offset points",
                              ha="center", va="bottom", fontsize=10,
                              fontweight="normal", color="#202B33")
                label = f"{level['state']}\n{level['energy_cm_inverse']:,.0f} cm⁻¹"
                if index in scoped:
                    axes.vlines(threshold, index + 0.04, index + 0.18, color="#454545",
                                linewidth=1.1, linestyles=":", zorder=2)
                    axes.annotate(f"Latva ≈ {threshold:,.0f}", (threshold, index + 0.18),
                                  xytext=(0, -6), textcoords="offset points", ha="center", va="top",
                                  fontsize=8, color="#48545D")
                    status = level.get("latva_status")
                    if status:
                        # Report its supplied classification; never apply it to another ion/state.
                        label += "\n" + fill(str(status).replace("_", " "), width=25)
                labels.append(label)
            axes.set_yticks(np.arange(len(levels)), labels)
            axes.set_ylim(len(levels) - 0.5, -0.65)
            axes.set_xlabel("Signed gap, ΔE = E(ligand triplet) − E(metal) (cm$^{-1}$)")
            axes.spines[["top", "right", "left"]].set_visible(False)
            axes.spines["bottom"].set_color("#75808A")
            axes.spines["bottom"].set_linewidth(0.7)
            axes.tick_params(axis="y", length=0, pad=12, labelsize=9)
            axes.tick_params(axis="x", length=3.5, width=0.7, pad=5, color="#75808A")
            axes.grid(False)
            save(canvas, "antenna_energy_alignment")
    return tuple(files)
