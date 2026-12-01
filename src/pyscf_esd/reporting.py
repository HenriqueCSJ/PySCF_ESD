"""Human-readable and machine-readable reports from retained calculation data."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np

from .spectral_properties import HARTREE_TO_EV, HARTREE_TO_WAVENUMBER


def _properties(result):
    if isinstance(result, Mapping):
        return result
    properties = getattr(result, "physical_properties", None)
    if not isinstance(properties, Mapping):
        raise TypeError("provide a physical_properties mapping or a result exposing physical_properties")
    return properties


def _number(value):
    return "unavailable" if value is None else f"{value:.8g}"


def _section(lines, title):
    """Keep the plain-text report navigable in terminals and saved files."""
    lines.extend(("", title, "-" * len(title)))


def _lifetime(value, *, undefined=False):
    if value is None:
        return "undefined" if undefined else "unavailable"
    text = f"{_number(value)} s"
    if 1e-12 <= value < 1e-5:
        text += f"  ({value * 1e9:.6g} ns)"
    return text


def _energy(wn, *, wavelength=True):
    if wn is None:
        return "unavailable"
    ev = wn * (HARTREE_TO_EV / HARTREE_TO_WAVENUMBER)
    text = f"{wn:.3f} cm^-1  ({ev:.6g} eV)"
    if wavelength and wn >= 1e7 / np.finfo(float).max:
        text += f"  {1e7 / wn:.4f} nm"
    return text


def _assignment(state):
    def quanta(values):
        return " ".join(f"v{i}={q}" for i, q in enumerate(values, 1) if q) or "0"
    if "quanta" in state:
        return quanta(state["quanta"])
    if "dvr_level" in state:
        label = f"level {state['dvr_level']}"
        if "spectator_quanta" in state:
            label += f", spectators {quanta(state['spectator_quanta'])}"
        return label
    return "unassigned"


def _direction(lines, direction, band, profile):
    _section(lines, direction.capitalize())
    lines.append(f"  Spectrum coverage  {band.get('coverage_status', 'unassessed')}")
    if band.get("line_count") is None:
        lines.append("  No retained line spectrum available.")
        return
    lines.append(f"  Retained lines  {band['line_count']}  ({band['nonzero_weight_line_count']} with signal)")
    basis = band.get("retained_basis")
    if basis:
        lines.append(f"  Retained quanta cutoffs (initial, final)  "
                     f"{basis['initial_max_quanta']}, {basis['final_max_quanta']}")
    for key, label in (("initial_population_coverage", "Initial population captured"),
                       ("final_dipole_strength_coverage", "Final dipole strength captured")):
        if band.get(key) is not None:
            lines.append(f"  {label}  {band[key]:.6%}")
    if "population_weighted_dipole_strength_sum_au2" in band:
        lines.append(f"  Population-weighted dipole strength  {band['population_weighted_dipole_strength_sum_au2']:.8g} au^2")
    for key, label, unit, order in (
        ("population_weighted_oscillator_strength_sum", "Retained oscillator strength", "", "M1"),
        ("vacuum_radiative_rate_s_inverse", "Retained vacuum radiative rate", " s^-1", "M3"),
        ("vacuum_radiant_power_w_per_excited_molecule", "Retained vacuum radiant power", " W/excited molecule", "M4"),
    ):
        if key in band:
            moment = band.get("positive_photon_moments", {}).get(order, {})
            status = moment.get("status", "unassessed")
            if moment.get("coverage_lower_bound") is not None:
                status += f", coverage >= {moment['coverage_lower_bound']:.6%}"
            lines.append(f"  {label}  {_number(band[key])}{unit}  ({order} {status})")
    if "vacuum_radiative_lifetime_s" in band:
        lifetime = band["vacuum_radiative_lifetime_s"]
        lines.append(f"  Radiative lifetime from retained lines  {_lifetime(lifetime, undefined=True)}")
    if band.get("origin_00_line"):
        lines.append("  Assigned 0-0 line  " + _energy(band["origin_00_line"]["photon_energy"]["cm_inverse"]))
        origin_fraction = band["origin_00_line"].get("weight_fraction")
        if origin_fraction is not None:
            lines.append(f"  Fraction of retained signal in the 0-0 line  {origin_fraction:.6%}")
    for key, label in (("centroid_energy", "Weighted stick centroid"),
                       ("energy_standard_deviation", "Stick energy standard deviation")):
        if band.get(key):
            lines.append(f"  {label}  " + _energy(band[key]["cm_inverse"], wavelength=key == "centroid_energy"))
    limits = band.get("retained_signal_energy_range")
    if limits:
        lines.append(f"  Retained signal range  {limits['minimum']['cm_inverse']:.3f} to "
                     f"{limits['maximum']['cm_inverse']:.3f} cm^-1")
    if profile:
        lines.append("  Gaussian envelope maximum on wavenumber axis  " + _energy(profile["local_quadratic_peak_cm^-1"]))
        lines.append(f"  Gaussian broadening sigma  {_number(profile['sigma_cm^-1'])} cm^-1"
                     + (f", kernel FWHM {_number(profile['kernel_fwhm_cm^-1'])} cm^-1"
                        if "kernel_fwhm_cm^-1" in profile else ""))
        if "peak_vacuum_molar_absorptivity_L_mol^-1_cm^-1" in profile:
            lines.append(f"  Model peak molar absorptivity (vacuum optical convention)  "
                         f"{profile['peak_vacuum_molar_absorptivity_L_mol^-1_cm^-1']:.8g} L mol^-1 cm^-1")
        half = profile.get("global_peak_half_maximum")
        if half:
            width = half["width_cm^-1"]
            lines.append("  Width of the strongest envelope peak at half maximum  "
                         + ("unavailable (grid boundary)" if width is None else f"{_number(width)} cm^-1"))
            if half["number_of_regions_at_half_maximum"] > 1:
                lines.append(f"  Separate regions reaching half the peak height  {half['number_of_regions_at_half_maximum']}")
    fractions = band.get("condon_herzberg_teller", {}).get("fractions_of_total_signal")
    if fractions:
        lines.append("  FC / HT / signed interference fractions  " + " / ".join(
            f"{fractions[k]:.6%}" for k in ("condon_strength_au2", "ht_strength_au2", "condon_ht_interference_au2")))
    if band.get("excited_initial_vibration_weight_fraction") is not None:
        lines.append(f"  Signal from initially excited vibrations  {band['excited_initial_vibration_weight_fraction']:.6%}")
    xyz = band.get("cartesian_dipole_strength", {}).get("signal_fraction_xyz")
    if xyz is not None:
        lines.append("  Molecular-frame signal fractions (x, y, z)  " + ", ".join(f"{x:.6%}" for x in xyz))
    strongest = band.get("dominant_lines") or ([band["strongest_line"]] if band.get("strongest_line") else [])
    if strongest:
        scheme = band.get("assignment_scheme") or "unassigned"
        lines.append(f"  Strongest retained lines, ranked by contribution ({scheme})")
        lines.append("    Rank   Energy / cm^-1   Energy / eV   Vacuum / nm    Signal fraction   Initial -> final")
        for i, line in enumerate(strongest, 1):
            label = _assignment(line.get("initial_assignment", {})) + " -> " + _assignment(line.get("final_assignment", {}))
            wn = line["photon_energy"]["cm_inverse"]
            ev = wn * (HARTREE_TO_EV / HARTREE_TO_WAVENUMBER)
            wavelength = f"{1e7 / wn:.4f}" if wn >= 1e7 / np.finfo(float).max else "unavailable"
            lines.append(f"    {i:>4}   {wn:>14.3f}   {ev:>11.6g}   {wavelength:>11}"
                         f"   {line['weight_fraction']:>15.4%}   {label}")
        lines.append("  Signal fractions use the retained absorption oscillator strength or emission photon rate.")


def _trace_direction(lines, direction, band, peak, detailed, show_origin):
    _section(lines, direction.capitalize())
    lines.append(f"  All-quanta harmonic trace  {band['coverage_status']}")
    for key, label in (("profile_status", "Gaussian profile status"), ("moment_status", "Unbroadened moment status")):
        if band.get(key) is not None:
            lines.append(f"  {label}  {band[key]}")
    grid = band.get("profile")
    if grid is not None:
        sample = grid["gaussian_grid"]
        lines.append(f"  Gaussian profile  {sample['points']} points at {sample['step_cm_inverse']:.6g} cm^-1")
        if "minimum_cm_inverse" in sample and "maximum_cm_inverse" in sample:
            lines.append(f"  Sampled wavenumber range  {sample['minimum_cm_inverse']:.3f} to "
                         f"{sample['maximum_cm_inverse']:.3f} cm^-1")
        if sample.get("kernel_fwhm"):
            lines.append(f"  Gaussian kernel FWHM  {_number(sample['kernel_fwhm']['cm_inverse'])} cm^-1")
        maximum = peak["local_quadratic_peak_cm^-1"] if peak else None
        if maximum is None and sample.get("peak") is not None:
            maximum = sample["peak"]["position"]["cm_inverse"]
        if maximum is not None:
            lines.append("  Gaussian envelope maximum on wavenumber axis  " + _energy(maximum))
        elif sample.get("peak") is None:
            lines.append("  Gaussian profile signal  zero")
    elif band.get("profile_reason"):
        lines.append(f"  Gaussian profile unavailable  {band['profile_reason']}")
    if band.get("moment_reason"):
        lines.append(f"  Trace moment qualification  {band['moment_reason']}")
    trace = band.get("trace_moments")
    if trace is None:
        return
    if show_origin and trace["photon_origin_00_hartree"] is not None:
        lines.append("  Harmonic 0-0 energy  " + _energy(trace["photon_origin_00_hartree"] * HARTREE_TO_WAVENUMBER))
    lines.append(f"  Requested relative positive-photon moment tolerance  {trace['relative_tolerance']:.6g}")
    for key, label, unit, order in (
        ("population_weighted_oscillator_strength_sum", "Population-weighted oscillator strength", "", "M1"),
        ("vacuum_radiative_rate_s_inverse", "Vacuum radiative rate", " s^-1", "M3"),
        ("vacuum_radiant_power_w_per_excited_molecule", "Vacuum radiant power", " W/excited molecule", "M4"),
    ):
        if key in trace:
            value = trace[key]
            qualifier = f"{_number(value)}{unit}" if value is not None else "unavailable"
            status = trace.get("moments", {}).get(order, {}).get("status")
            lines.append(f"  {label}  {qualifier}  ({order}" + (f" {status}" if status else "") + ")")
    if "vacuum_radiative_lifetime_s" in trace:
        lifetime = trace["vacuum_radiative_lifetime_s"]
        lines.append(f"  Vacuum radiative lifetime  {_lifetime(lifetime)}")
    if detailed:
        lines.append("  Unbroadened moments by order")
        for order, moment in trace["moments"].items():
            lines.append(f"    {order}  all lines {_number(moment['all_line_moment'])}"
                         f"  positive photons {_number(moment['positive_photon_moment'])}  {moment['units']}")
            lines.append(f"      Numerical error estimate {_number(moment['numerical_error_estimate'])}"
                         f"  nonpositive tail bound {_number(moment['nonpositive_tail_upper_bound'])}"
                         f"  positive-photon error estimate {_number(moment['positive_photon_error_estimate'])}")
        lines.append("  " + trace["error_interpretation"])


def _label(key):
    return key.replace("_", " ").replace("cm inverse", "cm^-1").replace("s inverse", "s^-1")


def _detail(lines, name, value, depth=0):
    """Render nested numeric records, keeping vectors on one line and matrices row by row."""
    prefix = "  " * depth + _label(name)
    if isinstance(value, Mapping):
        lines.append(prefix)
        for key, item in value.items():
            _detail(lines, str(key), item, depth + 1)
    elif isinstance(value, (list, tuple, np.ndarray)):
        if any(isinstance(item, (Mapping, list, tuple, np.ndarray)) for item in value):
            lines.append(prefix)
            for i, item in enumerate(value, 1):
                _detail(lines, f"[{i}]", item, depth + 1)
        else:
            lines.append(prefix + "  [" + ", ".join(_scalar(item) for item in value) + "]")
    else:
        lines.append(prefix + "  " + _scalar(value))


def _scalar(value):
    if isinstance(value, (float, np.floating)):
        return _number(value)
    return "unavailable" if value is None else str(value)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__} in the report")


def _model_summary(lines, props):
    vg = props.get("vertical_gradient")
    if vg:
        _section(lines, "Vertical-gradient model")
        for key, label in (("vertical_excitation_hartree", "Vertical excitation"),
                           ("reorganization_energy_hartree", "Quadratic reorganization energy")):
            if vg.get(key) is not None:
                lines.append(f"  {label}  " + _energy(vg[key] * HARTREE_TO_WAVENUMBER,
                                                     wavelength=key == "vertical_excitation_hartree"))
        lines.append("  The modeled excited well uses the ground-state curvature and excited-state gradient.")
    anharmonic = props.get("anharmonic")
    if anharmonic:
        _section(lines, "Anharmonic model and qualification")
        for key in ("status", "policy", "solver", "dipole_model", "energy_evaluations", "known_scope"):
            if anharmonic.get(key) is not None:
                lines.append(f"  {_label(key).capitalize()}  {_scalar(anharmonic[key])}")
        for reason in anharmonic.get("reasons", ()):
            lines.append(f"  Qualification  {reason}")
        for direction, record in anharmonic.get("spectrum", {}).items():
            lines.append(f"  {direction.capitalize()} nuclear convergence")
            for key in ("grid_size", "overlap_count", "max_grid_energy_shift_hartree",
                        "max_grid_strength_error_fraction", "max_boundary_probability", "minimum_wall_margin_hartree"):
                if record.get(key) is not None:
                    lines.append(f"    {_label(key)}  {_scalar(record[key])}")
            for name in ("initial_vci", "final_vci"):
                if record.get(name):
                    checks = record[name]
                    parts = [f"{_label(key)} {_scalar(checks[key])}" for key in
                             ("basis_count", "states_retained", "max_basis_shift_hartree", "max_tail_shift_hartree")
                             if checks.get(key) is not None]
                    lines.append(f"    {_label(name)}  " + "; ".join(parts))
            partition = record.get("thermal_partition") or record.get("initial_vci", {}).get("thermal_partition")
            if partition:
                _detail(lines, "thermal_partition", partition, 2)


def _harmonic_detail(lines, harmonic):
    """Use comparable columns for scalar mode descriptors, retaining all extra records."""
    lines.append("harmonic reference")
    for key, value in harmonic.items():
        if key not in {"ground_at_excited", "excited_at_ground"}:
            _detail(lines, key, value, 1)
            continue
        lines.append("  " + _label(key))
        modes = value.get("modes", ())
        if modes:
            lines.append("    Mode   Frequency / cm^-1   Displacement / (sqrt(me) bohr)   Huang-Rhys factor   Reorganization / cm^-1")
            for row in modes:
                lines.append(f"    {row['mode']:>4}   {row['frequency_cm^-1']:>17.3f}"
                             f"   {row['displacement_sqrt_electron_mass_bohr']:>31.8g}"
                             f"   {row['huang_rhys_displacement_factor']:>17.8g}"
                             f"   {row['quadratic_reorganization_cm^-1']:>22.3f}")
            lines.append("    me denotes the electron mass; mode indices are one-based within this surface.")
            lines.append("    Huang-Rhys factors describe displacements; with mode mixing they do not partition signal.")
            standard = {"mode", "frequency_cm^-1", "displacement_sqrt_electron_mass_bohr",
                        "huang_rhys_displacement_factor", "quadratic_reorganization_cm^-1"}
            for row in modes:
                extra = {name: item for name, item in row.items() if name not in standard}
                if extra:
                    _detail(lines, f"mode {row['mode']} additional quantities", extra, 2)
        for name, item in value.items():
            if name != "modes":
                _detail(lines, name, item, 2)


def _prepared_summary(lines, props, detailed):
    """Surface the common observables without inventing missing prepared metadata."""
    handled = set()
    if props.get("model_used") == "harmonic_trace_moments":
        _trace_direction(lines, props.get("process", "prepared trace"),
                         {"coverage_status": "see individual moment qualifications", "trace_moments": props},
                         None, detailed, True)
        handled.update(("process", "photon_origin_00_hartree", "relative_tolerance", "moments",
                        "population_weighted_oscillator_strength_sum", "vacuum_radiative_rate_s_inverse",
                        "vacuum_radiative_lifetime_s", "vacuum_radiant_power_w_per_excited_molecule",
                        "error_interpretation"))
    else:
        _section(lines, "Prepared physical observables")
        for key, label in (("origin_00_energy", "Model 0-0 energy"),
                           ("pre_broadening_centroid_energy", "Pre-broadening weighted centroid")):
            if key in props:
                energy = props[key]
                lines.append(f"  {label}  " + _energy(None if energy is None else energy["cm_inverse"]))
                handled.add(key)
        if props.get("photon_origin_00_hartree") is not None:
            lines.append("  Model 0-0 energy  " + _energy(props["photon_origin_00_hartree"] * HARTREE_TO_WAVENUMBER))
            handled.add("photon_origin_00_hartree")
        for key, label, unit in (
            ("population_weighted_oscillator_strength_sum", "Population-weighted oscillator strength", ""),
            ("vacuum_radiative_rate_s_inverse", "Vacuum radiative rate", " s^-1"),
            ("vacuum_radiant_power_w_per_excited_molecule", "Vacuum radiant power", " W/excited molecule"),
        ):
            if key in props:
                value = props[key]
                lines.append(f"  {label}  {_number(value)}" + (unit if value is not None else ""))
                handled.add(key)
        if "vacuum_radiative_lifetime_s" in props:
            lines.append("  Vacuum radiative lifetime  " + _lifetime(props["vacuum_radiative_lifetime_s"]))
            handled.add("vacuum_radiative_lifetime_s")
        if props.get("gaussian_grid"):
            grid = props["gaussian_grid"]
            lines.append(f"  Gaussian profile  {grid['points']} points at {_number(grid['step_cm_inverse'])} cm^-1")
            lines.append(f"  Sampled wavenumber range  {grid['minimum_cm_inverse']:.3f} to "
                         f"{grid['maximum_cm_inverse']:.3f} cm^-1")
            if grid.get("peak"):
                lines.append("  Sampled Gaussian envelope maximum  " + _energy(grid["peak"]["position"]["cm_inverse"]))
            if grid.get("kernel_fwhm"):
                lines.append(f"  Gaussian kernel FWHM  {_number(grid['kernel_fwhm']['cm_inverse'])} cm^-1")
        if props.get("coverage"):
            _detail(lines, "coverage", props["coverage"], 1)
        if props.get("model_used") == "prepared_phosphorescence_ah":
            _section(lines, "Triplet sublevel contributions")
            lines.append("  Rates retain the supplied spin-sublevel populations and vibrational weights.")
            for sublevel in props.get("sublevels", ()):
                lines.append(f"  Sublevel {sublevel['sublevel_index']}  population {sublevel['sublevel_population']:.6%}")
                lines.append("    0-0 energy  " + _energy(sublevel["origin_00"]["cm_inverse"]))
                lines.append("    Population-weighted vacuum rate  "
                             + _number(sublevel["population_weighted_vacuum_rate_s_inverse"]) + " s^-1")
                qualification = sublevel.get("positive_photon_moments", {}).get("M3", {}).get("status", "unassessed")
                lines.append(f"    Spectrum coverage  {sublevel.get('coverage_status', 'unassessed')}; M3 {qualification}; "
                             f"rate resolved {sublevel['rate_resolved']}")
                if detailed:
                    _direction(lines, f"Sublevel {sublevel['sublevel_index']} emission", sublevel, None)
            handled.add("sublevels")
        if props.get("positive_photon_moments"):
            for order, moment in props["positive_photon_moments"].items():
                lines.append(f"  Ensemble {order} qualification  {moment.get('status', 'unassessed')}")
    if detailed:
        _section(lines, "Detailed physical quantities")
        for key, value in props.items():
            if key not in handled | {"model_used", "temperature_kelvin", "electronic_method", "electronic_validation",
                                     "schema_version", "run_status", "incomplete_reason", "spectral_engine",
                                     "output_files", "run_context", "line_scope", "radiative_lifetime_definition"}:
                _detail(lines, key, value, 1)


def _output_files(lines, props):
    if props.get("output_files"):
        _section(lines, "Output files")
        for name, filename in props["output_files"].items():
            lines.append(f"  {_label(name)}  {filename}")


def _method_context(lines, props):
    references = []
    model = props.get("model_used")
    trace = (props.get("spectral_engine") == "trace" or model == "harmonic_trace_moments"
             or any(band.get("representation") == "all_quanta_harmonic_trace"
                    for band in (props.get("spectra") or {}).values()))
    if trace:
        references.append(("Thermal harmonic correlation-function context: Baiardi, Bloino and Barone, "
                           "J. Chem. Theory Comput. 9, 4097-4115 (2013)", "https://doi.org/10.1021/ct400450k"))
    elif model in {"ah_fc", "ah_ht", "vg", "prepared_phosphorescence_ah"}:
        references.append(("Harmonic vibronic context: Santoro et al., J. Chem. Phys. 126, 084509 (2007)",
                           "https://doi.org/10.1063/1.2437197"))
    if props.get("electronic_validation") == "workflow_prepared":
        references.append(("PySCF electronic-structure framework: Sun et al., J. Chem. Phys. 153, 024109 (2020)",
                           "https://doi.org/10.1063/5.0006074"))
    if any(record.get("optimizer", {}).get("selected") == "geometric"
           for record in props.get("geometry_optimization", {}).values()):
        references.append(("geomeTRIC geometry optimizer: Wang and Song, J. Chem. Phys. 144, 214108 (2016)",
                           "https://doi.org/10.1063/1.4952956"))
    if references:
        _section(lines, "Method context")
        for citation, url in references:
            lines.extend(("  " + citation, "    " + url))
        lines.append("  Method references describe the formalism; supplied electronic data retain their own source attribution.")


def format_physical_report(result_or_properties, *, detailed: bool = True) -> str:
    """Render the available physical quantities from a result or saved properties.

    Accepts an object with ``physical_properties`` or a properties dictionary.
    The summary identifies the model and run status and presents the available
    observables, including spin-sublevel contributions for prepared
    phosphorescence. The detailed form adds available electronic, mode,
    assignment, and convergence records. Rendering uses existing data.
    """
    props = _properties(result_or_properties)
    lines = ["PySCF ESD physical results", "=" * 26]
    _section(lines, "Calculation and model")
    for key in ("run_status", "incomplete_reason", "model_used", "spectral_engine", "electronic_method", "electronic_validation"):
        if props.get(key) is not None:
            lines.append(f"{_label(key).capitalize()}  {props[key]}")
    context = props.get("run_context", {})
    if context.get("input_file") is not None:
        lines.append(f"Input file  {context['input_file']}")
    if context.get("elapsed_before_export_s") is not None:
        lines.append(f"Elapsed before export  {context['elapsed_before_export_s']:.3f} s")
    if context.get("openmp_threads") is not None:
        lines.append(f"OpenMP threads  {context['openmp_threads']}")
    if props.get("temperature_kelvin") is not None:
        lines.append(f"Temperature  {props['temperature_kelvin']:.6g} K")
    settings = props.get("electronic_model", {})
    method = [str(settings[k]) for k in ("functional", "basis", "backend") if settings.get(k)]
    if "solvent" in settings:
        method.append(f"C-PCM ({settings['solvent']})" if settings["solvent"] else "gas phase")
    if method:
        lines.append("Electronic settings  " + " / ".join(method))
    if settings.get("charge") is not None:
        lines.append(f"Molecular charge  {settings['charge']}")
    if props.get("target_coverage") is not None:
        lines.append(f"Requested coverage  {props['target_coverage']:.6%}")
    if props.get("reference_target_index") is not None or props.get("electronic_states"):
        _section(lines, "Electronic state selection")
    if props.get("reference_target_index") is not None:
        lines.append(f"Selected singlet at the ground minimum  S{props['reference_target_index'] + 1}")
    for key, label in (("at_ground_minimum", "ground minimum"), ("at_excited_minimum", "excited minimum")):
        endpoint = props.get("electronic_states", {}).get(key, {})
        root = endpoint.get("selected_singlet_root")
        if root is None or endpoint.get("selected_excitation_hartree") is None:
            continue
        gap = endpoint["selected_excitation_hartree"] * HARTREE_TO_WAVENUMBER
        strengths = endpoint.get("length_gauge_oscillator_strengths")
        line = f"Vertical S0 -> S{root} at the {label}  {_energy(gap)}"
        if strengths is not None:
            line += f"  f = {_number(strengths[root - 1])}"
        lines.append(line)
        character = endpoint.get("dominant_orbital_pairs_by_root")
        if character:
            pairs = character[root - 1]["pairs"]
            if pairs:
                terms = [f"MO {p['occupied_mo']} -> {p['virtual_mo']} ({p['weight_fraction']:.2%})" for p in pairs]
                lines.append("  Leading orbital pairs by squared TDA amplitude  " + ", ".join(terms))
    tracking = props.get("state_tracking", {})
    if tracking or props.get("geometry_optimization"):
        _section(lines, "Electronic and geometry diagnostics")
        if tracking.get("minimum_tracking_overlap") is not None:
            lines.append(f"  Minimum state-tracking overlap  {_number(tracking['minimum_tracking_overlap'])}")
        if tracking.get("minimum_tracking_gap_hartree") is not None:
            lines.append("  Minimum tracked-state energy gap  "
                         + _energy(tracking["minimum_tracking_gap_hartree"] * HARTREE_TO_WAVENUMBER, wavelength=False))
        if tracking.get("visited_singlet_roots") is not None:
            lines.append("  Visited singlet roots  " + ", ".join(f"S{root}" for root in tracking["visited_singlet_roots"]))
        for surface, record in props.get("geometry_optimization", {}).items():
            selected = record.get("optimizer", {}).get("selected")
            if selected:
                lines.append(f"  {surface.capitalize()} geometry optimizer  {selected}")
            for key in ("checked_stationary_geometries", "local_minima_found"):
                if record.get(key) is not None:
                    lines.append(f"  {surface.capitalize()} {_label(key)}  {record[key]}")
    spectra = props.get("spectra")
    if spectra is None:
        _prepared_summary(lines, props, detailed)
        if props.get("line_scope"):
            _section(lines, "Scope and interpretation")
            lines.append(props["line_scope"])
        if props.get("radiative_lifetime_definition"):
            lines.append(props["radiative_lifetime_definition"])
        _method_context(lines, props)
        _output_files(lines, props)
        return "\n".join(lines) + "\n"
    _model_summary(lines, props)
    if not spectra:
        lines.append("No retained spectrum available.")
    for direction, band in spectra.items():
        peak = props.get("gaussian_profiles", {}).get(direction)
        if band.get("representation") == "all_quanta_harmonic_trace":
            _trace_direction(lines, direction, band, peak, detailed, "harmonic_reference" not in props)
        else:
            _direction(lines, direction, band, peak)
    if props.get("paired"):
        _section(lines, f"Absorption minus emission ({props['paired']['coverage_status']})")
        for key, label in (("absorption_minus_emission_centroid_energy", "Centroid separation"),
                           ("absorption_minus_emission_strongest_stick_energy", "Strongest-stick separation")):
            if props["paired"].get(key):
                lines.append(f"  {label}  " + _energy(props["paired"][key]["cm_inverse"], wavelength=False))
    if "gaussian_peak_stokes_shift_cm^-1" in props:
        lines.append("  Gaussian peak Stokes shift  " + _energy(props["gaussian_peak_stokes_shift_cm^-1"], wavelength=False))
        if props.get("gaussian_peak_difference_below_grid_spacing"):
            lines.append("  Gaussian profile peaks coincide within one grid spacing.")
    if "electronic_relaxation" in props:
        gaps = props["electronic_relaxation"]["energy_differences_cm^-1"]
        _section(lines, "Electronic gaps and relaxation")
        for key, label in (("vertical_absorption", "Vertical absorption at the ground minimum"),
                           ("vertical_emission", "Vertical emission at the excited minimum"),
                           ("adiabatic_electronic_gap", "Adiabatic electronic gap"),
                           ("excited_relaxation_from_ground", "Excited-state relaxation"),
                           ("ground_deformation_at_excited", "Ground-state deformation")):
            if key in gaps:
                lines.append(f"  {label}  " + _energy(gaps[key], wavelength=key.startswith("vertical")))
    if "harmonic_reference" in props:
        harmonic = props["harmonic_reference"]
        _section(lines, "Harmonic reference")
        lines.append("  Harmonic 0-0 energy  " + _energy(harmonic["harmonic_00_cm^-1"]))
        if "harmonic_zpe_shift_cm^-1" in harmonic:
            lines.append(f"  Zero-point energy difference  {harmonic['harmonic_zpe_shift_cm^-1']:.3f} cm^-1")
        if "ground_zpe_cm^-1" in harmonic and "excited_zpe_cm^-1" in harmonic:
            lines.append(f"  Ground / excited harmonic zero-point energies  "
                         f"{harmonic['ground_zpe_cm^-1']:.3f} / {harmonic['excited_zpe_cm^-1']:.3f} cm^-1")
        for section, label in (("ground_at_excited", "Ground"), ("excited_at_ground", "Excited")):
            if section in harmonic:
                lines.append(f"  {label}-surface quadratic reorganization  "
                             f"{harmonic[section]['total_quadratic_reorganization_cm^-1']:.3f} cm^-1")
    if props.get("line_scope"):
        _section(lines, "Scope and interpretation")
        lines.append(props["line_scope"])
    if "emission" in spectra and props.get("radiative_lifetime_definition"):
        lines.append(props["radiative_lifetime_definition"])
    if detailed:
        _section(lines, "Detailed physical quantities")
        summary_fields = {"schema_version", "run_status", "incomplete_reason", "model_used", "spectral_engine", "electronic_method",
                          "electronic_validation", "temperature_kelvin", "target_coverage", "reference_target_index",
                          "line_scope", "radiative_lifetime_definition", "spectra", "paired", "output_files",
                          "run_diagnostics", "run_context", "gaussian_peak_stokes_shift_cm^-1",
                          "gaussian_peak_difference_below_grid_spacing"}
        for key, value in props.items():
            if key == "atom_symbols" and "atom_symbols" in props.get("molecular_structure", {}):
                continue
            if key not in summary_fields and value is not None:
                if key == "harmonic_reference":
                    _harmonic_detail(lines, value)
                else:
                    _detail(lines, key, value)
        for direction, band in spectra.items():
            for key in ("origin_00_line", "dominant_lines", "moment_weight", "positive_photon_moments",
                        "condon_herzberg_teller", "cartesian_dipole_strength", "emitting_state_rates_status",
                        "represented_initial_population", "emitting_vibrational_states", "final_mode_statistics"):
                if band.get(key) is not None:
                    _detail(lines, direction + " " + key, band[key])
    _method_context(lines, props)
    _output_files(lines, props)
    return "\n".join(lines) + "\n"


def write_physical_report(result_or_properties, path) -> None:
    """Export existing properties as detailed UTF-8 text or full-precision JSON.

    Select the format with the ``.txt`` or ``.json`` filename suffix. This accepts
    the same result objects and saved dictionaries as ``format_physical_report``.
    """
    path = Path(path)
    props = _properties(result_or_properties)
    if path.suffix.lower() == ".txt":
        content = format_physical_report(props)
    elif path.suffix.lower() == ".json":
        content = json.dumps(props, indent=2, ensure_ascii=False, allow_nan=False, default=_json_value) + "\n"
    else:
        raise ValueError("the report filename must end in .txt or .json")
    path.write_text(content, encoding="utf-8")
