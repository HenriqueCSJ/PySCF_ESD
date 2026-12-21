"""Human-readable summaries and working plots from a branching result."""

from pathlib import Path

import numpy as np

from .antenna_tables import _write


def branching_headline(result):
    """State whether the inferred fraction has an experimental calibration."""
    if result["fraction"] is not None:
        return f"{result['fraction']:.1%} direct transfer with the supplied calibration"
    conditional = result["conditional_fraction"]
    if conditional is not None:
        return f"Physical fraction indeterminate. Conditional fit: {conditional:.1%} direct."
    return "Physical fraction indeterminate. No unique conditional estimate."


def _ranges(ranges):
    return ", ".join(f"{lo:.1%}–{hi:.1%}" for lo, hi in ranges)


def branching_rows(result, quantity):
    """Describe units, denominator and source of each reported quantity."""
    rows = [
        ("Direct route", f"{result['source']} → {result['targets'][0]}"),
        ("Cascade entry", f"{result['source']} → {result['targets'][1]}"),
        ("Total rate of selected donor transfers", quantity(result["total_rate_s_inverse"], "s⁻¹")),
        ("Fraction denominator", "Selected donor transfer events"),
        ("Direct fraction over the profile margin", _ranges(result["profile"]["ranges"])),
        ("Profile margin", f"{result['profile']['margin']:.2%} additive NRMSE, descriptive"),
    ]
    feed = result["feeding"]
    resolved = result["fraction"] is not None
    if feed:
        labels = {"assumed": "assumed", "free": "varied in fit", "supplied_bounds": "bounded by input",
                  "selective_excitation": "selective-excitation calibration"}
        rows.extend([
            ("Intermediate feeding yield in fit scenario", f"{feed['scenario_yield']:.1%} ({labels[feed['origin']]})"),
            ("Allowed feeding yield", _ranges([feed["yield_bounds"]])),
            ("Feeding yield over the profile margin", _ranges(feed["profile_ranges"])),
            ("Intermediate feeding rate in fit scenario", quantity(feed["scenario_rate_s_inverse"], "s⁻¹")),
            ("Intermediate total exit rate", quantity(feed["intermediate_exit_s_inverse"], "s⁻¹")),
            ("Intermediate lifetime", quantity(feed["scenario_exit_lifetime_s"], "s")),
        ])
    for state, rate in result["scenario_partial_rates_s_inverse"].items():
        prefix = "Fitted rate" if resolved else "Scenario rate"
        rows.append((f"{prefix} to {state}", quantity(rate, "s⁻¹")))
    for state, probability in result["scenario_first_entries_per_preparation"].items():
        rows.append((f"Scenario first entry to {state} per preparation", f"{probability:.1%}"))
    for name, trace in result["traces"].items():
        windows = "; ".join(f"{label} {lo:.3g}–{hi:.3g} s" for label, (lo, hi) in trace["windows_s"].items())
        rows.append((f"{name} probe calibration", f"{trace['probe_origin']} weights, {trace['gain_source'].replace('_', ' ')} gain"))
        rows.append((f"{name} windows", windows))
    return rows


def write_branching_tables(output: Path, result: dict) -> tuple[str, ...]:
    """Export full-precision trace samples and profile points as tidy CSV."""
    traces = []
    for name, trace in result["traces"].items():
        for i, t in enumerate(trace["times_s"]):
            common = {"channel": name, "time_s": t, "role": trace["roles"][i]}
            traces.append(dict(common, series="measured", state="", signal=trace["observed"][i],
                               signal_unit=trace["signal_unit"]))
            traces.extend(dict(common, series=label, state="", signal=y[i], signal_unit=trace["signal_unit"])
                          for label, y in trace["predictions"].items())
            traces.extend(dict(common, series="fit_component", state=label, signal=y[i],
                               signal_unit=trace["signal_unit"]) for label, y in trace["contributions"].items())
            traces.append(dict(common, series="normalized_residual", state="",
                               signal=trace["residual_normalized"][i], signal_unit="fraction of measured peak"))
    profile = result["profile"]
    records = [{"direct_fraction": f, "feeding_yield": eta, "nrmse": error}
               for eta, row in zip(profile["feeding_yields"] or [None],
                                   profile["nrmse_surface"] or [profile["nrmse"]])
               for f, error in zip(profile["fractions"], row)]
    return (
        _write(output, "branching-traces.csv", ("channel", "time_s", "role", "series", "state",
                                               "signal", "signal_unit"), traces),
        _write(output, "branching-profile.csv", ("direct_fraction", "feeding_yield", "nrmse"), records),
    )


def write_branching_plots(output: Path, result: dict) -> tuple[str, ...]:
    """Draw trace comparisons, signed residuals and profile from report arrays."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    from .antenna_plots import _encoding, _style

    def figure(*size):
        fig = Figure(figsize=size, layout="constrained", facecolor="white")
        FigureCanvasAgg(fig)
        return fig

    files = []

    def save(fig, name):
        for suffix in ("png", "svg"):
            filename = f"{name}.{suffix}"
            fig.savefig(output / filename, dpi=180)
            files.append(filename)

    with rc_context({"svg.fonttype": "none", "font.size": 10, "axes.labelcolor": "#263746",
                     "axes.titlecolor": "#263746", "savefig.facecolor": "white"}):
        fig = figure(10.8, 2.6 * len(result["traces"]) + .6)
        fig.suptitle("Optical traces and transfer-branch fit", weight="bold")
        for axes, (name, trace) in zip(fig.subplots(len(result["traces"]), 2, squeeze=False),
                                        result["traces"].items()):
            ax, residual = axes
            t = np.asarray(trace["times_s"]) * 1.e9
            roles = np.asarray(trace["roles"])
            for axis in axes:
                _style(axis)
                positive = t[t > 0.]
                use_log = positive.size and positive.max() / positive.min() >= 500.
                if use_log:
                    axis.set_xscale("symlog", linthresh=float(positive.min()))
                axis.set_xlabel("Time (ns, symlog)" if use_log else "Time (ns)")
                for label, limits in trace["windows_s"].items():
                    color = "#dcebf1" if label == "fit" else "#eeeeee" if label == "gain" else "#f8ead9"
                    axis.axvspan(limits[0] * 1.e9, limits[1] * 1.e9, color=color, alpha=.55, zorder=0)
                if t.size > 1:
                    axis.set_xlim(t.min(), t.max())
            ax.set_title(name, loc="left", fontweight="bold")
            residual.set_title("Fit residual", loc="left")
            ax.set_ylabel(f"Signal ({trace['signal_unit']})")
            residual.set_ylabel("Error (% of measured peak)")
            curves = trace["predictions"]
            ax.plot(t, curves["direct_only"], ":", color="#5c6b73", label="Direct only")
            ax.plot(t, curves["cascade_only"], "--", color="#9e5734", label="Cascade only")
            ax.plot(t, curves["fit"], color="#174f74", lw=2.2, label="Fitted scenario")
            if len(trace["contributions"]) > 1:
                for index, (state, value) in enumerate(trace["contributions"].items()):
                    style = _encoding(index + 2)
                    ax.plot(t, value, lw=1.2, label=f"Fit · {state}", **style)
            ax.scatter(t, trace["observed"], color="#20252b", s=8, label="Data", zorder=4)
            ax.legend(loc="best", fontsize=8, framealpha=.91, ncol=2)
            residual.axhline(0., lw=.8, color="#606c76")
            error = 100 * np.asarray(trace["residual_normalized"])
            for mask, marker, color, label in (
                (roles == "fit", "o", "#174f74", "Fit samples"),
                (roles == "gain", "s", "#51575c", "Gain samples"),
                (~np.isin(roles, ["fit", "gain", "display"]), "^", "#9e5734", "Check samples"),
                (roles == "display", ".", "#777777", "Other samples"),
            ):
                if mask.any():
                    residual.scatter(t[mask], error[mask], s=13, marker=marker, color=color, label=label)
            residual.legend(loc="best", fontsize=8, framealpha=.91)
        save(fig, "branching-traces")

        profile = result["profile"]
        f = np.asarray(profile["fractions"])
        surface = profile["nrmse_surface"]
        fig = figure(9.8 if surface is not None else 7.2, 4.4)
        fig.suptitle("Sensitivity of the direct transfer fraction", weight="bold")
        axes = fig.subplots(1, 2 if surface is not None else 1, squeeze=False)[0]
        ax = axes[0]
        _style(ax)
        ax.set(xlabel="Direct transfer fraction", ylabel="Normalized RMSE", xlim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        for lo, hi in profile["ranges"]:
            ax.axvspan(lo, hi, alpha=.24, color="#7eb2cc")
        threshold = profile["minimum"] + profile["margin"]
        ax.axhline(threshold, color="#a3542a", ls="--", lw=1.1, label="Descriptive margin")
        ax.plot(f, profile["nrmse"], lw=2, color="#174f74", label="Profile")
        conditional = result["conditional_fraction"]
        if conditional is not None:
            ax.axvline(conditional, color="#263746", ls=":", lw=1, label="Selected fit")
        ax.set_ylim(bottom=0.)
        ax.legend(loc="best", fontsize=9)
        if surface is not None:
            ax = axes[1]
            eta = np.asarray(profile["feeding_yields"])
            z = np.asarray(surface)
            mesh = ax.pcolormesh(f, eta, 100 * z, shading="auto", cmap="viridis_r")
            ax.set(xlabel="Direct transfer fraction", ylabel="Intermediate feeding yield",
                   xlim=(0., 1.), ylim=(eta[0], eta[-1]))
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            if z.min() < threshold < z.max():
                ax.contour(f, eta, z, levels=[threshold], colors=["white"], linewidths=1.15)
            fig.colorbar(mesh, ax=ax, label="Normalized RMSE (%)")
        save(fig, "branching-profile")
    return tuple(files)
