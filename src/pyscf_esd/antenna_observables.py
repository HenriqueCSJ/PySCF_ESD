"""Quantitative sensitization, loss budgets and excitation action spectra."""

from collections.abc import Mapping
from functools import cache
from math import fsum, isfinite

import numpy as np

from .antenna_kinetics import AntennaKinetics, _real_array, _unit_interval


def _finite(value):
    value = float(value)
    return value if isfinite(value) else None


def _group(network, states, label, *, required=True):
    mask = network._state_mask(states)
    result = tuple(state for state, selected in zip(network.states, mask) if selected)
    if required and not result:
        raise ValueError(f"{label} must contain at least one state")
    return result


def _conditional_initial(network, initial, group):
    indices = network._state_mask(group)
    fraction = float(initial[indices].sum())
    if fraction == 0:
        return fraction, None
    return fraction, np.where(indices, initial, 0.0) / fraction


def _excitation_scan(scan, network, ligand, metal, direct_yield):
    wave = _real_array(scan["wavelength_nm"], "excitation wavelengths")
    if wave.ndim != 1 or not wave.size or np.any(wave <= 0) or np.any(np.diff(wave) <= 0):
        raise ValueError("excitation wavelengths must be positive and strictly increasing")
    spectra = scan["molar_absorptivity_l_mol_inverse_cm_inverse"]
    if not isinstance(spectra, Mapping) or not spectra:
        raise ValueError("provide per-state molar absorptivities for the excitation scan")
    keys = {"wavelength_nm", "molar_absorptivity_l_mol_inverse_cm_inverse"}
    if scan.keys() - keys:
        raise ValueError(f"unknown excitation scan fields: {sorted(scan.keys() - keys)}")

    total_absorption = np.zeros_like(wave)
    absorption = {}
    brightness = np.zeros((3, wave.size))
    for state, values in spectra.items():
        network._index(state)
        curve = _real_array(values, f"molar absorptivity for {state}")
        if curve.shape != wave.shape or np.any(curve < 0.0):
            raise ValueError("each state's molar absorptivity must be nonnegative on the excitation grid")
        absorption[state] = curve
        total_absorption += curve
        group = 0 if state in ligand else 1 if state in metal else 2
        if np.any(curve):
            yield_to_metal = direct_yield(state)
            brightness[group] += np.multiply(curve, yield_to_metal, where=curve > 0, out=np.zeros_like(curve))
    if not np.all(np.isfinite(total_absorption)):
        raise FloatingPointError("total molar absorptivity exceeds the numerical range")
    total_brightness = brightness.sum(axis=0)
    positive = total_absorption > 0
    excitation = {state: np.divide(curve, total_absorption, out=np.zeros_like(wave), where=positive)
                  for state, curve in absorption.items()}
    return {
        "wavelength_nm": wave.tolist(),
        "molar_absorptivity_l_mol_inverse_cm_inverse": total_absorption.tolist(),
        "initial_state_fractions_per_absorbed_photon": {
            state: [float(fraction) if absorbed else None for fraction, absorbed in zip(fractions, positive)]
            for state, fractions in excitation.items()
        },
        "metal_photons_per_absorbed_photon": [
            _finite(b / e) if e else None for b, e in zip(total_brightness, total_absorption)
        ],
        "metal_brightness_l_mol_inverse_cm_inverse": [_finite(value) for value in total_brightness],
        "metal_brightness_contributions_l_mol_inverse_cm_inverse": {
            label: [_finite(value) for value in row]
            for label, row in zip(("ligand_excitation", "direct_metal_excitation", "other_excitation"), brightness)
        },
    }


def quantify_antenna(
    network: AntennaKinetics,
    initial,
    *,
    ligand_states,
    metal_states,
    donor_states=(),
    intrinsic_initial=None,
    horizon_s=None,
    excitation_scan=None,
) -> dict:
    """Quantify antenna action for declared ligand and metal excited states.

    Initial populations are probabilities per absorbed photon. Separate
    direct excitation and ligand excitation using the supplied state
    groups. A metal photon is a radiative event from one of the metal
    states. Compare the ligand-conditioned metal yield with an explicitly
    supplied direct-metal preparation. Return distinct first-entry and
    gross-transfer statistics even when energy can transfer back.
    """
    if not isinstance(network, AntennaKinetics):
        raise TypeError("quantify_antenna requires an AntennaKinetics network")
    ligand = _group(network, ligand_states, "ligand_states")
    metal = _group(network, metal_states, "metal_states")
    donors = _group(network, donor_states, "donor_states", required=False)
    if set(ligand) & set(metal):
        raise ValueError("ligand_states and metal_states must be disjoint")
    if set(donors) - set(ligand):
        raise ValueError("donor_states must be a subset of ligand_states")
    initial = network._initial(initial)
    ligand_fraction, ligand_initial = _conditional_initial(network, initial, ligand)
    metal_fraction, _ = _conditional_initial(network, initial, metal)
    reference = None if intrinsic_initial is None else network._initial(intrinsic_initial)
    if reference is not None and np.any(reference[~network._state_mask(metal)] > 0):
        raise ValueError("intrinsic_initial must prepare only metal states")

    events = network.transitions
    metal_photon = np.array([event.kind == "radiative" and event.source in metal for event in events], dtype=bool)
    ligand_photon = np.array([event.kind == "radiative" and event.source in ligand for event in events], dtype=bool)

    @cache
    def direct_yield(state):
        counts = network.integrated_events({state: 1.0}, horizon_s)
        return float(counts[metal_photon].sum())

    def yield_from(counts):
        return None if counts is None else _finite(counts[metal_photon].sum())

    start_counts = network.integrated_events(initial, horizon_s)
    ligand_counts = None if ligand_initial is None else network.integrated_events(ligand_initial, horizon_s)
    direct_counts = None if reference is None else network.integrated_events(reference, horizon_s)
    ligand_yield, intrinsic_yield = yield_from(ligand_counts), yield_from(direct_counts)
    ratio = None
    if ligand_yield is not None and intrinsic_yield is not None and intrinsic_yield > 0:
        ratio = _finite(ligand_yield / intrinsic_yield)

    ligand_entries = (None if ligand_initial is None else
                      network.first_entry_probabilities(metal, ligand_initial, horizon_s))
    hit = None if ligand_entries is None else _unit_interval(fsum(ligand_entries.values()))
    entry_yield = None
    if horizon_s is None and hit:
        # The original network, including back transfer, evolves after entry.
        entry_yield = _finite(sum(p * direct_yield(state) for state, p in ligand_entries.items() if p > 0) / hit)

    by_channel = []
    rate_pairs = {}
    direction_counts = {"forward": 0.0, "back": 0.0}
    events_by_kind = {}
    terminal_states = set(network.states) - {event.source for event in events if event.rate_s > 0}
    terminal_nonradiative = {}
    terminal_radiative = 0.0
    for index, (event, count) in enumerate(zip(events, start_counts)):
        events_by_kind[event.kind] = events_by_kind.get(event.kind, 0.0) + count
        if event.target is None or (event.target in terminal_states and event.target != event.source):
            if event.kind == "radiative":
                terminal_radiative += count
            else:
                terminal_nonradiative[event.kind] = terminal_nonradiative.get(event.kind, 0.0) + count
        direction = None
        if event.source in ligand and event.target in metal:
            direction = "forward"
        elif event.source in metal and event.target in ligand:
            direction = "back"
        if direction is not None:
            direction_counts[direction] += count
            key = (direction, event.source, event.target)
            rate_pairs[key] = rate_pairs.get(key, 0.0) + event.rate_s
            by_channel.append({
                "transition_index": index, "source": event.source, "target": event.target,
                "kind": event.kind, "direction": direction, "rate_s_inverse": event.rate_s,
                "events_per_absorbed_photon": _finite(count),
                "events_per_ligand_excitation": None if ligand_counts is None else _finite(ligand_counts[index]),
            })
    # All exits to terminal or external sinks occur at most once.
    initial_terminal = sum(initial[network._index(state)] for state in terminal_states)
    terminal_total = terminal_radiative + sum(terminal_nonradiative.values())
    forward, back = direction_counts["forward"], direction_counts["back"]
    result = {
        "integration_horizon_s": None if horizon_s is None else float(horizon_s),
        "initial_ligand_fraction": ligand_fraction,
        "initial_metal_fraction": metal_fraction,
        "first_metal_entry_per_absorbed_photon": network.first_entry_probabilities(metal, initial, horizon_s),
        "first_metal_entry_per_ligand_excitation": ligand_entries,
        "metal_capture_probability_per_ligand_excitation": hit,
        "donor_to_metal_first_entry_probabilities": {
            donor: network.first_entry_probabilities(metal, {donor: 1.0}, horizon_s) for donor in donors
        },
        "metal_photons_per_absorbed_photon": yield_from(start_counts),
        "ligand_photons_per_absorbed_photon": _finite(start_counts[ligand_photon].sum()),
        "metal_photons_per_ligand_excitation": ligand_yield,
        "metal_photons_per_direct_metal_excitation": intrinsic_yield,
        "metal_photons_conditional_on_first_metal_entry_from_ligand": entry_yield,
        "ligand_to_direct_metal_yield_ratio": ratio,
        "transfer_channels": by_channel,
        "direct_ligand_metal_events_per_absorbed_photon": {
            "forward": _finite(forward), "back": _finite(back),
            "net": _finite(forward - back) if isfinite(forward) and isfinite(back) else None,
        },
        "direct_ligand_metal_pair_rates": [
            {"direction": direction, "source": source, "target": target, "rate_s_inverse": _finite(rate)}
            for (direction, source, target), rate in rate_pairs.items()
        ],
        "events_per_absorbed_photon_by_kind": {kind: _finite(count) for kind, count in events_by_kind.items()},
        "terminal_budget_per_absorbed_photon": {
            "initially_terminal": float(initial_terminal),
            "radiative_exit": _finite(terminal_radiative),
            "nonradiative_exit_by_kind": {kind: _finite(count) for kind, count in terminal_nonradiative.items()},
            "remaining_or_trapped": _unit_interval(1.0 - initial_terminal - terminal_total),
        },
    }
    if excitation_scan is not None:
        if not isinstance(excitation_scan, Mapping):
            raise ValueError("excitation_scan must contain a wavelength grid and per-state curves")
        result["excitation_spectrum"] = _excitation_scan(excitation_scan, network, ligand, metal, direct_yield)
    return result
