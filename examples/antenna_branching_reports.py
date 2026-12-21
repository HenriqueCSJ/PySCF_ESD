"""Prepare two input files for the standard PySCF ESD antenna report command."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from pyscf_esd import AntennaKinetics, Transition, gaussian_response
from validate_antenna_eu_gd import _DATA, _EU_INITIAL, _eu_network, _path_inputs, _read_traces


def calibrated_example():
    """Generate a reproducible synthetic trace set with a known feeding loss."""
    donor, upper, lower, terminal = "Ligand T1", "Metal upper", "Metal lower", "Metal emitter"
    states = [donor, upper, lower, terminal]
    total, exit_upper = 1.2e9, 6.25e8
    direct, feeding = .325, .70
    fixed = (
        Transition(lower, terminal, 3e7, "relaxation"),
        Transition(terminal, None, 1.8e7, "radiative", "terminal band"),
        Transition(terminal, None, 2e6, "dark"),
    )
    generating = AntennaKinetics(states, (
        Transition(donor, upper, total * (1. - direct), "transfer"),
        Transition(donor, lower, total * direct, "transfer"),
        Transition(upper, lower, exit_upper * feeding, "relaxation"),
        Transition(upper, None, exit_upper * (1. - feeding), "dark"),
        *fixed,
    ))
    seed = (
        Transition(donor, upper, total, "transfer"),
        Transition(upper, lower, exit_upper, "relaxation"),
        *fixed,
    )
    initial = {donor: 1.}
    t = np.linspace(0., 80e-9, 161)
    delays, mass = gaussian_response(60e-12)
    elapsed = t[:, None] - delays
    pop = np.zeros((*elapsed.shape, len(states)))
    pop[elapsed >= 0.] = generating.populations(elapsed[elapsed >= 0.], initial)
    convolved = np.einsum("tds,d->ts", pop, mass)
    # Optical cross-sensitivity is deliberately nonzero for the lower-state
    # channel. Finite calibration bounds are input information in this case.
    probes = {"Upper band": {upper: .8}, "Lower band": {lower: .9, upper: .25},
              "Terminal band": {terminal: .75}}
    traces = {}
    for name, weights in probes.items():
        signal = convolved @ [weights.get(state, 0.) for state in states]
        traces[name] = {
            "times_s": t.tolist(), "signal": signal.tolist(), "probe": weights, "gain": 1.,
            "probe_origin": "calibrated", "fit_window_s": [0., 40e-9],
            "checks_s": {"withheld decay": [40e-9, 81e-9]}, "gaussian_fwhm_s": 60e-12,
            "signal_unit": "common calibrated units",
        }
    return {
        "schema_version": 1, "states": states, "rates": [asdict(event) for event in seed],
        "initial": initial, "times_s": t.tolist(),
        "conditions": {
            "sample": "Synthetic antenna benchmark with a measured-style calibration",
            "data_basis": "Simulated optical signals with known non-unit feeding and spectral overlap",
            "reference_network": "General population and emission tables describe the prepared input graph.",
        },
        "branching": {
            "source": donor, "targets": [lower, upper], "kind": "transfer",
            "fraction_points": 201, "yield_points": 31, "resolution": .01, "traces": traces,
            "feeding": {"kind": "relaxation", "loss_kind": "dark", "yield_bounds": [.55, .85],
                        "selective_excitation": {"intermediate_signal": .0014, "destination_signal": .002}},
        },
    }


def eu_thf_example():
    """Prepare digitized Miyazaki et al. Fig. S7 with the original fit windows."""
    traces = _read_traces(_DATA)
    decays, probes, _ = _path_inputs(traces)
    network = _eu_network(decays["490"]["lifetime_s"], decays["585"]["lifetime_s"]).network
    channels = {}
    for wavelength, probe in probes.items():
        times, signal = traces[f"eu_pl_{wavelength}"].T
        channels[f"{wavelength} nm"] = {
            "times_s": times.tolist(), "signal": signal.tolist(), "probe": probe["probe"],
            "probe_origin": "assumed", "gain_window_s": list(probe["gain_window_s"]),
            "signal_unit": "digitized relative intensity",
        }
    channels["585 nm"].update(fit_window_s=[5e-10, 1e-8], checks_s={
        "withheld early rise": [1e-10, 5e-10], "plateau": [1e-8, 1e-7],
    })
    for wavelength in ("490", "615"):
        channels[f"{wavelength} nm"]["checks_s"] = {"withheld rise": list(probes[wavelength]["rise_window_s"])}
    return {
        "schema_version": 1, "states": list(network.states),
        "rates": [asdict(e) for e in network.transitions],
        "times_s": traces["eu_pl_615"][:, 0].tolist(), "initial": _EU_INITIAL,
        "conditions": {
            "sample": "Eu(hfa)₃(TPPO)₂ in argon-bubbled THF, excited at 315 nm",
            "data_basis": "Digitized, individually normalized traces from Fig. S7",
            "donor_lifetimes": "Eu 65.4 ps; Gd reference 1.2 µs (matched-background transfer estimate)",
            "intermediate_decays": "Fitted to the 490 nm and 585 nm decay windows",
            "optical_response": "Impulse in this fit; the measured instrument kernel is unavailable",
            "reference_network": "General population and emission tables describe the prepared pure cascade.",
        },
        "references": [
            {"id": "miyazaki2024", "title": "Full Picture of Energy Transfer in a Trivalent Europium Complex",
             "citation": "Miyazaki et al. (2024)", "url": "https://doi.org/10.1021/acs.jpclett.4c02417",
             "sections": ["data", "branching"]},
            {"id": "miyazaki_si", "title": "Supporting information and digitized trace source, Fig. S7",
             "citation": "Miyazaki et al. (2024), Fig. S7", "url": "https://doi.org/10.1021/acs.jpclett.4c02417.s001",
             "sections": ["data", "branching"]},
        ],
        "branching": {
            "source": "hfa_T1", "targets": ["Eu_5D1", "Eu_5D2"], "kind": "ligand_to_metal",
            "feeding": {"kind": "metal_relaxation", "loss_kind": "metal_quenching", "assumed_yield": 1.},
            "fraction_points": 1001, "traces": channels,
        },
    }


def main():
    """Write the versioned input pair to an existing or new output directory."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for the two prepared JSON files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, model in (("calibrated", calibrated_example()), ("eu-thf", eu_thf_example())):
        path = args.output / f"{name}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(model, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(path)


if __name__ == "__main__":
    main()
