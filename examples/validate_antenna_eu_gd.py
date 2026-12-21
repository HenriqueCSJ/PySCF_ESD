"""Replay published Eu/Gd(hfa)3(TPPO)2 kinetics without electronic calculations."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar, nnls

from pyscf_esd.antenna_branching import fit_transfer_branching, split_transfer
from pyscf_esd.antenna_kinetics import AntennaKinetics, Transition
from pyscf_esd.antenna_experiment import estimate_donor_transfer, estimate_metal_decay, estimate_sensitization
from pyscf_esd.antenna_observables import quantify_antenna
from pyscf_esd.antenna_rise import assess_rise_contrast, compare_rise_predictions, fit_decay_lifetime, gaussian_response
from pyscf_esd.antenna_workflow import AntennaPhotophysics


_DATA = Path(__file__).with_name("antenna_eu_gd_data") / "traces.csv"
_EU_STATES = ("hfa_S1", "hfa_T1", "Eu_5D2", "Eu_5D1", "Eu_5D0")
_EU_INITIAL = {"hfa_S1": 1.0}
_EU_BRANCH = 0.75
_TAU_S_EU = 1.51e-12
_TAU_T_EU = 65.4e-12
_TAU_T_GD = 1.2e-6
_EU_EMISSION = 800.0
_EU_QUENCHING = 450.0
_RMSE_LIMIT = 0.10


def _read_traces(path):
    traces = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            traces[row["trace_id"]].append((float(row["time_s"]), float(row["signal"])))
    result = {}
    for trace_id, rows in traces.items():
        data = np.asarray(sorted(rows), dtype=float)
        if not np.isfinite(data).all() or len(data) < 8 or np.any(np.diff(data[:, 0]) <= 0):
            raise ValueError(f"{trace_id} requires finite points and strictly increasing times")
        result[trace_id] = data
    return result


def _tail_lifetime(data, start, stop):
    # Preserve the original replay's inclusive upper endpoint.
    fit = fit_decay_lifetime(*data.T, (start, np.nextafter(stop, np.inf)))
    fit["time_window_s"] = [start, stop]
    return fit.pop("lifetime_s"), fit


def _shape_comparison(signal, predicted, test, *, gain=True):
    signal = np.asarray(signal)
    predicted = np.asarray(predicted)
    calibrated_gain = 1.0
    if gain:
        calibration = ~test
        curve = predicted[calibration]
        calibrated_gain = max(0.0, float(curve @ signal[calibration] / (curve @ curve)))
    residual = signal[test] - calibrated_gain * predicted[test]
    scale = np.max(np.abs(signal))
    rmse = float(np.sqrt(np.mean(residual**2)) / scale)
    return {
        "gain": calibrated_gain, "held_out_points": int(test.sum()),
        "normalized_rmse": rmse, "normalized_max_error": float(np.max(np.abs(residual)) / scale),
        "passes_shape_threshold": bool(rmse <= _RMSE_LIMIT),
    }


def _eu_network(decay_d2, decay_d1, *, entry="Eu_5D2"):
    return AntennaPhotophysics(_EU_STATES, rates=(
        Transition("hfa_S1", "hfa_T1", _EU_BRANCH / _TAU_S_EU, "ISC"),
        Transition("hfa_S1", None, (1.0 - _EU_BRANCH) / _TAU_S_EU, "ligand_loss"),
        Transition("hfa_T1", entry, 1 / _TAU_T_EU - 1 / _TAU_T_GD, "ligand_to_metal"),
        Transition("hfa_T1", None, 1 / _TAU_T_GD, "ligand_loss"),
        Transition("Eu_5D2", "Eu_5D1", 1 / decay_d2, "metal_relaxation"),
        Transition("Eu_5D1", "Eu_5D0", 1 / decay_d1, "metal_relaxation"),
        Transition("Eu_5D0", None, _EU_EMISSION, "radiative", "Eu_5D0_emission"),
        Transition("Eu_5D0", None, _EU_QUENCHING, "metal_quenching"),
    ))


def _eu_pl_comparison(network, traces):
    # The earliest 100 ps of these optical traces are omitted because the
    # measured instrument response function was not published.
    results = {}
    for index, detection in enumerate((490, 585, 615), start=2):
        data = traces[f"eu_pl_{detection}"]
        times, signal = data[data[:, 0] >= 1.e-10].T
        if detection == 615:
            prepared = network.simulate(times, _EU_INITIAL)
            predicted = np.asarray(prepared["photoluminescence"]["band_photon_flux_s_inverse"]["Eu_5D0_emission"])
        else:
            # Earlier bands serve as relative state-selective probes. Their
            # partial radiative rates were not assigned in the cascade.
            predicted = network.network.populations(times, _EU_INITIAL)[:, index]
        test = np.arange(len(times)) % 2 == 1
        results[str(detection)] = _shape_comparison(signal, predicted, test)
        results[str(detection)].update({
            "detection_wavelength_nm": detection, "excitation_wavelength_nm": 315,
            "time_range_s": [float(times[0]), float(times[-1])],
            "kinetic_parameter_use": "held_out" if detection == 615 else "decay_calibration",
        })
        if detection == 490:
            late = times >= 1e-9
            results["490"]["resolved_decay_after_1_ns"] = _shape_comparison(signal[late], predicted[late], test[late])
        if detection == 615:
            # Use the same fitted gain for the separate rise and late-tail
            # readouts. This exposes a systematic tail error that an
            # aggregate residual can hide on a logarithmic time grid.
            scaled = results["615"]["gain"] * predicted
            peak = np.max(np.abs(signal))
            rise = test & (times < 2.e-5)
            tail = test & ~rise
            results["615"]["rise_normalized_rmse"] = float(np.sqrt(np.mean((signal[rise] - scaled[rise])**2)) / peak)
            results["615"]["tail_normalized_rmse"] = float(np.sqrt(np.mean((signal[tail] - scaled[tail])**2)) / peak)
    return results


def _gd_pl_comparison(data):
    # Source SI Fig. S5 assigns 1.2 microseconds to the ligand triplet and
    # describes two exponential components. Fit a fast nuisance component
    # and positive emission weights on alternating bins, with fixed slow rate.
    times, signal = data[data[:, 0] >= 2.3e-7].T
    test = np.arange(len(times)) % 2 == 1
    calibration = ~test
    elapsed = times - times[0]
    slow = np.exp(-elapsed / _TAU_T_GD)

    def fit(log_tau):
        fast = np.exp(-elapsed / np.exp(log_tau))
        basis = np.column_stack((fast, slow))
        weights, error = nnls(basis[calibration], signal[calibration])
        return weights, error

    fitted = minimize_scalar(
        lambda value: fit(value)[1], bounds=(np.log(1e-9), np.log(_TAU_T_GD)), method="bounded",
    )
    fast_tau = float(np.exp(fitted.x))
    weights, _ = fit(fitted.x)
    network = AntennaKinetics(("fast", "triplet"), (
        Transition("fast", None, 1 / fast_tau, "decay"),
        Transition("triplet", None, 1 / _TAU_T_GD, "decay"),
    ))
    initial = weights / weights.sum()
    predicted = float(weights.sum()) * network.populations(elapsed, initial).sum(axis=1)
    result = _shape_comparison(signal, predicted, test, gain=False)
    result.update({
        "detection_wavelength_nm": 500, "excitation_wavelength_nm": 315,
        "time_range_s": [float(times[0]), float(times[-1])],
        "fixed_triplet_lifetime_s": _TAU_T_GD, "fast_empirical_lifetime_s": fast_tau,
        "fast_fraction_of_calibrated_signal_at_window_start": float(initial[0]),
    })
    return result


def validate(trace_file):
    traces = _read_traces(trace_file)
    tau_d2, cal_d2 = _tail_lifetime(traces["eu_pl_490"], 8e-10, 6e-9)
    tau_d1, cal_d1 = _tail_lifetime(traces["eu_pl_585"], 1e-7, 5e-6)
    eu = _eu_network(tau_d2, tau_d1)
    observables = quantify_antenna(
        eu.network, _EU_INITIAL, ligand_states=_EU_STATES[:2], metal_states=_EU_STATES[2:],
        donor_states="hfa_T1", intrinsic_initial={"Eu_5D0": 1.0},
    )
    direct_yield = _EU_EMISSION / (_EU_EMISSION + _EU_QUENCHING)
    return {
        "source": "https://doi.org/10.1021/acs.jpclett.4c02417",
        "data_source": "https://doi.org/10.1021/acs.jpclett.4c02417.s001",
        "sample_type": "digitized measured optical traces, Ar-bubbled THF",
        "normalized_rmse_threshold": _RMSE_LIMIT,
        "fit_only_to_decay_windows": {"Eu_5D2": cal_d2, "Eu_5D1": cal_d1},
        "lifetimes_s": {
            "Eu_hfa_S1": _TAU_S_EU, "Eu_hfa_T1": _TAU_T_EU,
            "Eu_5D2": tau_d2, "Eu_5D1": tau_d1,
            "Eu_5D0_fixed_separate_lifetime": 1 / (_EU_EMISSION + _EU_QUENCHING),
        },
        "Eu_TRPL": _eu_pl_comparison(eu, traces),
        "Gd_TRPL": _gd_pl_comparison(traces["gd_pl_500"]),
        "Eu_antenna_quantification": observables,
        "Eu_experimental_estimates": {
            "donor_transfer": asdict(estimate_donor_transfer(
                _TAU_T_EU, _TAU_T_GD, paired_sigma_s=0.2e-12, reference_sigma_s=0.01e-6,
            )),
            "metal_decay": asdict(estimate_metal_decay(
                0.80e-3, intrinsic_quantum_yield=direct_yield,
            )),
            "sensitization": asdict(estimate_sensitization(0.48, direct_yield)),
            "intrinsic_yield_source": "Table 1, derived using the Eu magnetic-dipole reference",
        },
        "Eu_published_yield_reconstruction": {
            "triplet_branch_from_Table1": _EU_BRANCH,
            "conditional_triplet_to_metal_probability": sum(
                observables["donor_to_metal_first_entry_probabilities"]["hfa_T1"].values(),
            ),
            "sensitization_probability": observables["metal_capture_probability_per_ligand_excitation"],
            "intrinsic_photon_yield": observables["metal_photons_per_direct_metal_excitation"],
            "photon_yield_after_ligand_excitation": observables["metal_photons_per_ligand_excitation"],
            "independent_yield_prediction": False,
        },
        "prompt_eu_pl_400": "The prompt ligand signal is limited by the instrument response; 1.51 ps is from TAS.",
    }


def _path_inputs(traces):
    decay_windows = {"490": (8e-10, 6e-9), "585": (1e-7, 5e-6)}
    fits = {nm: fit_decay_lifetime(*traces[f"eu_pl_{nm}"].T, bounds)
            for nm, bounds in decay_windows.items()}
    tau2 = fits["490"]["lifetime_s"]
    # All windows are half-open. The last sample of the late tail is included.
    tail_end = float(np.nextafter(traces["eu_pl_615"][-1, 0], np.inf))
    probes = {
        "490": dict(probe="Eu_5D2", rise_window_s=(1e-10, 8e-10),
                    gain_window_s=decay_windows["490"]),
        "585": dict(probe="Eu_5D1", rise_window_s=(1e-10, 1e-8),
                    gain_window_s=decay_windows["585"], crossing_level=0.5,
                    checks_s={"delayed_rise": (5e-10, 1e-8), "plateau": (1e-8, 1e-7)}),
        "615": dict(probe="Eu_5D0", rise_window_s=(0., 2e-5),
                    gain_window_s=(2e-5, 1e-4), crossing_level=0.5,
                    checks_s={"late_tail": (1e-4, tail_end)}),
    }
    scenarios = {
        "primary": (tau2, 0.), "gaussian_30ps": (tau2, 30e-12),
        "short_intermediate": (1.4e-9, 0.), "long_intermediate": (1.8e-9, 0.),
    }
    return fits, probes, scenarios


def compare_paths(trace_file):
    """Test pure entry routes with no rise samples in lifetime or gain fits."""
    traces = _read_traces(trace_file)
    fits, probes, scenarios = _path_inputs(traces)
    tau1 = fits["585"]["lifetime_s"]
    entries = {"direct": "Eu_5D1", "cascade": "Eu_5D2"}
    runs = {}
    for scenario, (intermediate_lifetime, width) in scenarios.items():
        networks = {name: _eu_network(intermediate_lifetime, tau1, entry=entry).network
                    for name, entry in entries.items()}
        runs[scenario] = {
            nm: compare_rise_predictions(
                networks, _EU_INITIAL, *traces[f"eu_pl_{nm}"].T,
                response=gaussian_response(width), **probe,
            ) for nm, probe in probes.items()
        }
    contrasts = {
        nm: assess_rise_contrast(
            {name: run[nm] for name, run in runs.items()}, windows=windows,
            resolution=0.02, error_limit=_RMSE_LIMIT,
        ) for nm, windows in (("585", ("rise", "delayed_rise")), ("615", ("rise",)))
    }
    return {
        "source": "https://doi.org/10.1021/acs.jpclett.4c02417",
        "data_source": "https://doi.org/10.1021/acs.jpclett.4c02417.s001",
        "sample": "Eu(hfa)3(TPPO)2 in Ar-bubbled THF, 315 nm excitation, digitized SI Fig. S7",
        "decay_fits": fits, "entry_states": entries, "initial": _EU_INITIAL,
        "fixed_inputs": {
            "singlet_s": _TAU_S_EU, "triplet_eu_s": _TAU_T_EU, "triplet_gd_s": _TAU_T_GD,
            "transfer_rate_s_inverse": 1 / _TAU_T_EU - 1 / _TAU_T_GD,
            "terminal_lifetime_s": 1 / (_EU_EMISSION + _EU_QUENCHING),
            "ligand_branch": _EU_BRANCH,
        },
        "scenarios": {k: {"intermediate_lifetime_s": t, "gaussian_fwhm_s": w}
                      for k, (t, w) in scenarios.items()},
        "method": [
            "Half-open windows in seconds. Each nonzero probe has one decay-only gain.",
            "Errors are prediction minus data divided by the full observed channel peak.",
            "The primary response is an impulse. The Gaussian is a sensitivity case only.",
            "585 nm tests the entry path. 615 nm tests downstream feeding. 490 nm is diagnostic.",
            "The 0.02 margin is descriptive. Digitized samples are correlated.",
            "A null preference means unresolved. No branching fraction is inferred.",
        ],
        "channels": runs.pop("primary"), "controls": runs, "contrasts": contrasts,
    }


def _branch_scenario(traces, probes, tau2, tau1, width):
    cascade = _eu_network(tau2, tau1).network
    response = gaussian_response(width)
    source, targets, kind = "hfa_T1", ("Eu_5D1", "Eu_5D2"), "ligand_to_metal"
    data = traces["eu_pl_585"]
    options = dict(source=source, targets=targets, kind=kind, probe=targets[0],
                   gain_window_s=probes["585"]["gain_window_s"], response=response)
    fit = fit_transfer_branching(
        cascade, _EU_INITIAL, *data.T, **options, fit_window_s=(5e-10, 1e-8),
        checks_s={"early": (1e-10, 5e-10), "plateau": (1e-8, 1e-7)},
    )
    full = fit_transfer_branching(
        cascade, _EU_INITIAL, *data.T, **options, fit_window_s=probes["585"]["rise_window_s"],
    )
    q = fit["fraction"]
    report = {
        "fit": fit, "intermediate_lifetime_s": tau2, "gaussian_fwhm_s": width,
        "full_rise_refit": {"fraction": full["fraction"], "profile_ranges": full["profile"]["ranges"],
                            "normalized_rmse": full["profile"]["minimum"]},
    }
    if q is None:
        return report
    mixed = split_transfer(cascade, source, {targets[0]: q, targets[1]: 1. - q}, kind=kind)
    entries = mixed.first_entry_probabilities(targets, _EU_INITIAL)
    report["first_entry_per_excitation"] = entries
    report["conditional_first_entry"] = {s: v / sum(entries.values()) for s, v in entries.items()}
    report["partial_rates_s_inverse"] = {
        e.target: e.rate_s for e in mixed.transitions if e.source == source and e.kind == kind
    }
    # Repropagate the actual mixed graph. Check channels never select q.
    checks = {}
    for nm, probe in probes.items():
        checks[nm] = compare_rise_predictions(
            {"mixed": mixed, "cascade": cascade}, _EU_INITIAL, *traces[f"eu_pl_{nm}"].T,
            response=response, **probe,
        )
    report["channels"] = checks
    mixed_y = np.asarray(checks["585"]["models"]["mixed"]["predicted"])
    baseline = fit["endpoints"]["second"]
    early = np.asarray(fit["masks"]["early"])
    delta = (mixed_y - baseline["predicted"]) / fit["peak"]
    report["early_test"] = {
        "advantage_over_cascade": (baseline["windows"]["early"]["normalized_rmse"]
                                   - fit["best"]["windows"]["early"]["normalized_rmse"]),
        "separation": float(np.sqrt(np.mean(delta[early]**2))),
        "max_profile_vs_network_difference": float(np.max(np.abs(mixed_y - fit["best"]["predicted"]))),
    }
    # For this sequential, unit-yield cascade the direct D1 signal equals
    # the intermediate population plus (1 - tau2/tau1) times cascaded D1.
    # Test the corresponding alternative detector without fitting leakage.
    ratio = q / (1. - q * tau2 / tau1)
    weighted = compare_rise_predictions(
        {"cascade": cascade, "mixed": mixed}, _EU_INITIAL, *data.T, response=response,
        **(probes["585"] | {"probe": {targets[0]: 1., targets[1]: ratio}}),
    )["models"]["cascade"]
    report["alternative_detector"] = {
        "hypothetical_relative_sensitivity": ratio, "gain": weighted["gain"],
        "predicted": weighted["predicted"],
        "max_difference": float(np.max(np.abs(mixed_y - weighted["predicted"]))),
    }
    return report


def fit_paths(trace_file):
    """Estimate an apparent branch under selective detection and unit feeding."""
    traces = _read_traces(trace_file)
    fits, probes, scenarios = _path_inputs(traces)
    tau1 = fits["585"]["lifetime_s"]
    runs = {name: _branch_scenario(traces, probes, tau2, tau1, width)
            for name, (tau2, width) in scenarios.items()}
    margin = 0.02
    return {
        "source": "https://doi.org/10.1021/acs.jpclett.4c02417",
        "data_source": "https://doi.org/10.1021/acs.jpclett.4c02417.s001",
        "sample": "Eu(hfa)3(TPPO)2, Ar-bubbled THF, 315 nm excitation, digitized SI Fig. S7",
        "decay_fits": fits, "total_transfer_s_inverse": 1 / _TAU_T_EU - 1 / _TAU_T_GD,
        "fixed_lifetimes_s": {"S1": _TAU_S_EU, "T1_Eu": _TAU_T_EU, "T1_Gd": _TAU_T_GD,
                              "Eu_5D0": 1 / (_EU_EMISSION + _EU_QUENCHING)},
        "ligand_branch": _EU_BRANCH, "normalized_rmse_limit": _RMSE_LIMIT, "margin": margin,
        "conditional_improvement_in_all_early_tests": all(
            "early_test" in run and run["early_test"]["advantage_over_cascade"] > margin
            and run["early_test"]["separation"] > margin for run in runs.values()
        ),
        "method": [
            "Conditional first entry to D1 assuming selective detection and unit D2 to D1 feeding.",
            "Only 585 nm from 0.5 to 10 ns fits the fraction. Gains use later decay samples only.",
            "The full rise refit is a sensitivity analysis using the early test points.",
            "The profile margin is descriptive. Digitized samples are correlated.",
            "The alternative detector is a counterfactual, not an observed spectral contribution.",
        ],
        "scenarios": runs,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=_DATA)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-paths", action="store_true",
                      help="Predict held-out rises for direct and sequential Eu feeding")
    mode.add_argument("--fit-branching", action="store_true",
                      help="Profile a conditional mixture of the two Eu feeding routes")
    args = parser.parse_args()
    replay = fit_paths if args.fit_branching else compare_paths if args.compare_paths else validate
    result = replay(args.traces)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
