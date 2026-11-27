"""Replay the geometry-screened TMCyt rates from the retained CAM-B3LYP archive."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from pyscf_esd.anharmonic_energy import assess_anharmonic_energy_mode
from pyscf_esd.ic import ICBroadening, load_ic_channel
from pyscf_esd.isc import ISCBroadening, load_isc_channel
from pyscf_esd.nonradiative_energy import run_energy_corrected_nonradiative


# The ordered topology is taken from this archive's amino-keto atom labels.
_BONDS = (
    ("O2", "C2"), ("C2", "N1"), ("N1", "C6"), ("C6", "C5"), ("C5", "C4"),
    ("C4", "N3"), ("N3", "C2"), ("C4", "Nexo"), ("C5", "C7"), ("C7", "C8"),
    ("C8", "C9"), ("C9", "C6"), ("N1", "H1"), ("Nexo", "Ha"), ("Nexo", "Hb"),
    ("C7", "H7a"), ("C7", "H7b"), ("C8", "H8a"), ("C8", "H8b"),
    ("C9", "H9a"), ("C9", "H9b"),
)


def _inputs(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _assess_surface(archive, state, labels):
    electronic, nuclear = archive / "electronic", archive / "nuclear"
    center = _inputs(electronic / state / "center.npz")
    samples = _inputs(electronic / "active" / f"native_{state}_energies.npz")
    request = _inputs(nuclear / "native_axis_grids" / f"{state}.npz")
    order = {name: index for index, name in enumerate(samples["point_id"])}
    requested_rows = [order[name] for name in request["point_id"]]
    np.testing.assert_allclose(samples["coordinates_bohr"][requested_rows], request["coordinates_bohr"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(samples["state"][requested_rows], request["state"])
    np.testing.assert_array_equal(center["symbols"], request["symbols"])
    bonds = {pair: tuple(labels.index(atom) for atom in pair) for pair in _BONDS}
    assessments = []
    for mode in np.unique(request["mode_index_1based"]):
        mask = request["mode_index_1based"] == mode
        rows = np.asarray(requested_rows)[mask]
        protected = list(bonds.values())
        if state == "T2" and mode == 52:
            # This mode was selected as an N–H stretch.
            protected = [indices for pair, indices in bonds.items() if pair not in {("Nexo", "Ha"), ("Nexo", "Hb")}]
        assessments.append(assess_anharmonic_energy_mode(
            int(mode) - 1, request["frequency_hartree"][mask][0],
            np.r_[0., request["radius_rms_signed"][mask]],
            np.r_[center["energy_hartree"], samples["energy_hartree"][rows]],
            np.concatenate((center["coordinates_bohr"][None], samples["coordinates_bohr"][rows])),
            protected_bonds=protected,
            held_out=np.r_[False, ~request["fit_row"][mask]],
            tracking_passed=np.r_[True, samples["tracking_passed"][rows]],
            linear_hartree_per_mass_weighted_au=request["linear_hartree_per_mass_weighted_au"][mask][0],
        ))
    return tuple(assessments)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="TMCyt_Nonradiative_CAM_20261126 archive")
    args = parser.parse_args()
    archive = args.archive
    labels = json.loads((archive / "electronic" / "geometry_labels.json").read_text(encoding="utf-8"))["atom_labels"]
    assessments = {state: _assess_surface(archive, state, labels) for state in ("S0", "S1", "T1", "T2")}
    prepared = archive / "nuclear" / "prepared"
    channels = {
        "IC": (load_ic_channel(prepared / "ic_raw.npz"), ICBroadening("gaussian", 25.)),
        "T1": (load_isc_channel(prepared / "isc_T1.npz"), ISCBroadening("gaussian", 25.)),
        "T2": (load_isc_channel(prepared / "isc_T2.npz"), ISCBroadening("gaussian", 25.)),
    }
    native = json.loads((archive / "nuclear" / "rates_native_IC_T1_T2.json").read_text(encoding="utf-8"))
    fluorescence = native["fluorescence"]["rate_s_inverse"]
    results = {
        key: run_energy_corrected_nonradiative(
            channel, broadening, initial_corrections=assessments[channel.initial_state],
            final_corrections=assessments[channel.final_state],
        ).to_dict()
        for key, (channel, broadening) in channels.items()
    }
    print(json.dumps({
        "channel_results": results,
        "mode_diagnostics": {state: {mode.mode + 1: mode.diagnostics for mode in modes}
                             for state, modes in assessments.items()},
        "fluorescence_s_inverse": fluorescence,
        "lifetime_ns": {kind: 1e9 / (fluorescence + sum(values[f"{kind}_rate_s_inverse"] for values in results.values()))
                        for kind in ("harmonic", "corrected")},
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
