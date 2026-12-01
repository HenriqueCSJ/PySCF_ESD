"""Replay published Eu/Gd(hfa)3(TPPO)2 kinetics without electronic calculations."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar, nnls

from pyscf_esd.antenna_kinetics import AntennaKinetics, Transition
from pyscf_esd.antenna_experiment import estimate_donor_transfer, estimate_metal_decay, estimate_sensitization
from pyscf_esd.antenna_observables import quantify_antenna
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
    selected = data[(data[:, 0] >= start) & (data[:, 0] <= stop)]
    if len(selected) < 6:
        raise ValueError(f"insufficient measured points for a decay from {start:g} to {stop:g} s")
    times, signal = selected.T
    elapsed = times - times[0]
    span = elapsed[-1]

    def fit(log_ratio):
        lifetime = span * np.exp(log_ratio)
        basis = np.exp(-elapsed / lifetime)
        amplitude = max(0.0, float(basis @ signal / (basis @ basis)))
        return float(np.linalg.norm(signal - amplitude * basis)**2)

    fitted = minimize_scalar(fit, bounds=(-7.0, 7.0), method="bounded")
    if not fitted.success or abs(fitted.x) > 6.9:
        raise ValueError("the selected decay interval did not resolve a lifetime")
    return float(span * np.exp(fitted.x)), {
        "time_window_s": [start, stop], "points": len(times),
        "rmse_signal_units": float(np.sqrt(fitted.fun / len(times))),
    }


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


def _eu_network(decay_d2, decay_d1):
    return AntennaPhotophysics(_EU_STATES, rates=(
        Transition("hfa_S1", "hfa_T1", _EU_BRANCH / _TAU_S_EU, "ISC"),
        Transition("hfa_S1", None, (1.0 - _EU_BRANCH) / _TAU_S_EU, "ligand_loss"),
        Transition("hfa_T1", "Eu_5D2", 1 / _TAU_T_EU - 1 / _TAU_T_GD, "ligand_to_metal"),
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


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=_DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(validate(args.traces), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
