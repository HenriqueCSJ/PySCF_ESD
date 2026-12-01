"""Resolved antenna transfer, emission and prepared population kinetics."""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import isfinite, pi, sqrt
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike

from .antenna_emission import EmissionLine
from .antenna_kinetics import AntennaKinetics, Transition, _label, _real_array
from .antenna_transfer import TransferChannel
from .spectral_properties import HARTREE_TO_EV, HARTREE_TO_WAVENUMBER


def _finite_or_none(value):
    value = float(value)
    return value if isfinite(value) else None


class AntennaPhotophysics:
    """Assemble independently prepared radiative and nonradiative channels.

    `states` is a sequence of labels or a mapping of labels to energies
    in eV on a common zero (None for unknown energies). Transfer inputs
    supply their direction-specific vibrational density and coupling.
    An entry in `rates` supplies a rate directly, including unresolved
    radiative bands without an energy. Each `emission_lines` entry carries
    an absolute line energy and one photon per radiative event.
    """

    def __init__(
        self,
        states: Iterable[str] | Mapping[str, float | None],
        *,
        rates: Iterable[Transition] = (),
        transfers: Iterable[TransferChannel] = (),
        emission_lines: Iterable[EmissionLine] = (),
    ):
        prepared = tuple(rates)
        self.transfers = tuple(transfers)
        self.emission_lines = tuple(emission_lines)
        labels = states if isinstance(states, str) else tuple(states)
        energies = dict(states) if isinstance(states, Mapping) else {}
        for energy in energies.values():
            if energy is not None and (isinstance(energy, (bool, np.bool_))
                                       or not isinstance(energy, Real) or not isfinite(energy)):
                raise ValueError("state energies must be finite real numbers in eV or null")
        if any(not isinstance(rate, Transition) for rate in prepared):
            raise TypeError("rates must contain Transition objects")
        if any(not isinstance(line, EmissionLine) for line in self.emission_lines):
            raise TypeError("emission_lines must contain EmissionLine objects")
        if any(not isinstance(channel, TransferChannel) for channel in self.transfers):
            raise TypeError("transfers must contain TransferChannel objects")

        transfer_pairs = set()
        supplied_transfers = {(rate.source, rate.target) for rate in prepared
                              if rate.kind in ("energy_transfer", "ligand_to_metal", "metal_to_ligand")}
        transfer_events = []
        resolved_transfers = []
        for channel in self.transfers:
            pair = (channel.donor, channel.acceptor)
            if pair in transfer_pairs:
                raise ValueError(f"duplicate transfer between the same resolved states: {pair!r}")
            if pair in supplied_transfers:
                raise ValueError(f"use one prepared rate or one golden-rule channel for {pair!r}")
            transfer_pairs.add(pair)
            donor, acceptor = (energies.get(label) for label in pair)
            if donor is not None and acceptor is not None:
                gap = float(donor - acceptor)
                if channel.gap_ev is not None and not np.isclose(channel.gap_ev, gap, atol=1e-8, rtol=0):
                    raise ValueError(f"transfer gap disagrees with donor minus acceptor energies: {pair!r}")
                channel = replace(channel, gap_ev=gap)
            resolved_transfers.append(channel)
            transfer_events.append(Transition(*pair, channel.rate_s_inverse, "energy_transfer"))

        direct_bands = {(rate.source, rate.target, rate.photon_band) for rate in prepared
                        if rate.kind == "radiative"}
        if any((line.source, line.target, line.photon_band) in direct_bands
               for line in self.emission_lines):
            raise ValueError("a radiative band and its resolved lines would count the same photons twice")
        line_events = tuple(Transition(line.source, line.target, line.rate_s, "radiative", line.photon_band)
                            for line in self.emission_lines)
        self.transfers = tuple(resolved_transfers)
        self.network = AntennaKinetics(labels, prepared + tuple(transfer_events) + line_events)
        self._energies = tuple(energies.get(label) for label in self.network.states)
        self._transfer_start = len(prepared)
        self._line_start = self._transfer_start + len(self.transfers)

    def simulate(
        self,
        times_s: ArrayLike,
        initial: Mapping[str, float] | ArrayLike,
        *,
        horizon_s: float | None = None,
        first_hit: Mapping[str, str | Iterable[str]] | None = None,
    ) -> dict:
        """Return populations, line photon fluxes, yields and first visits.

        Fluxes are photons per second per initial excitation. Integrated
        counts are per initial excitation, over the requested horizon or all
        time. A count is JSON null if the corresponding process is unbounded.
        """
        times = np.atleast_1d(_real_array(times_s, "observation times"))
        network = self.network
        population = network.populations(times, initial)
        counts = network.integrated_events(initial, horizon_s)
        initial_population = network._initial(initial)
        indices = {state: i for i, state in enumerate(network.states)}
        radiative_counts = []
        band_counts = {}
        band_flux = {}
        total_flux = np.zeros(times.shape)
        radiative_exit = np.zeros(len(network.states))
        transitions = []
        for i, (event, count) in enumerate(zip(network.transitions, counts)):
            row = {
                "source": event.source, "target": event.target,
                "kind": event.kind, "rate_s_inverse": event.rate_s,
                "isolated_channel_time_s": _finite_or_none(1.0 / event.rate_s) if event.rate_s else None,
                "rate_origin": "supplied",
                "events_per_initial_excitation": _finite_or_none(count),
            }
            if self._transfer_start <= i < self._line_start:
                channel = self.transfers[i - self._transfer_start]
                row.update(
                    rate_origin="golden_rule",
                    donor_minus_acceptor_ev=channel.gap_ev,
                    coupling_magnitude_ev=abs(channel.coupling_ev),
                    fcwd_ev_inverse=channel.fcwd_ev_inverse,
                )
            if event.kind == "radiative":
                row["photon_band"] = event.photon_band
                source = indices[event.source]
                if i >= self._line_start:
                    line = self.emission_lines[i - self._line_start]
                    if line.measured_rate_s is None:
                        row["rate_origin"] = "transition_strength"
                if event.target != event.source:
                    radiative_exit[source] += event.rate_s
                flux = population[:, source] * event.rate_s
                total_flux += flux
                radiative_counts.append(count)
                if event.photon_band is not None:
                    band = event.photon_band
                    band_counts[band] = band_counts.get(band, 0.0) + count
                    if band in band_flux:
                        band_flux[band] += flux
                    else:
                        band_flux[band] = flux.copy()
            transitions.append(row)

        lines = []
        for i, line in enumerate(self.emission_lines, self._line_start):
            wavenumber = line.photon_wavenumber_cm_inverse
            flux = population[:, indices[line.source]] * line.rate_s
            rate_e = line.vacuum_electric_rate_s
            rate_m = line.vacuum_magnetic_rate_s
            lines.append({
                "transition_index": i,
                "source": line.source, "target": line.target,
                "photon_band": line.photon_band,
                "photon_wavenumber_cm_inverse": wavenumber,
                "photon_energy_ev": line.photon_energy_hartree * HARTREE_TO_EV,
                "photon_energy_joule": line.photon_energy_joule,
                "vacuum_wavelength_nm": 1.0e7 / wavenumber,
                "rate_origin": "supplied" if line.measured_rate_s is not None else "transition_strength",
                "rate_s_inverse": line.rate_s,
                "vacuum_electric_rate_s_inverse": rate_e,
                "vacuum_magnetic_rate_s_inverse": rate_m,
                "electric_strength_ea0_squared": line.electric_strength_ea0_squared,
                "magnetic_strength_mu_b_squared": line.magnetic_strength_mu_b_squared,
                "upper_degeneracy": line.upper_degeneracy,
                "electric_medium_factor": line.electric_medium_factor if rate_e is not None else None,
                "magnetic_medium_factor": line.magnetic_medium_factor if rate_m is not None else None,
                "fraction_of_source_radiative_exit_rate": (
                    float(line.rate_s / radiative_exit[indices[line.source]])
                    if radiative_exit[indices[line.source]] else None
                ),
                "photons_per_initial_excitation": _finite_or_none(counts[i]),
                "photon_flux_s_inverse": flux.tolist(),
                "radiant_power_watt": (flux * line.photon_energy_joule).tolist(),
                "radiant_energy_joule_per_initial_excitation": _finite_or_none(counts[i] * line.photon_energy_joule),
            })

        hits = {}
        for name, targets in (first_hit or {}).items():
            _label(name, "first-hit group")
            names = (targets,) if isinstance(targets, str) else tuple(targets)
            if not names:
                raise ValueError("each first-hit group must contain at least one state")
            hits[name] = network.first_hit_probability(names, initial, horizon_s)

        total_photons = sum(radiative_counts)
        resolved_photons = float(counts[self._line_start:].sum())
        if not np.all(np.isfinite(total_flux)):
            raise FloatingPointError("photon flux exceeds the numerical range")
        exit_rates = -network.generator.diagonal()
        # Internal nonradiative steps count as exits from a state, even
        # when their population subsequently emits elsewhere.
        nonradiative = np.maximum(exit_rates - radiative_exit, 0.0)
        return {
            "states": list(network.states),
            "initial_population": dict(zip(network.states, initial_population.tolist())),
            "state_energies_ev": [_finite_or_none(e) if e is not None else None for e in self._energies],
            "times_s": times.tolist(),
            "populations": population.tolist(),
            "integrated_horizon_s": None if horizon_s is None else float(horizon_s),
            "transitions": transitions,
            "state_decay": {
                state: {
                    "total_exit_rate_s_inverse": float(exit_rate),
                    "radiative_exit_rate_s_inverse": float(rad),
                    "nonradiative_exit_rate_s_inverse": float(dark),
                    "single_visit_lifetime_s": _finite_or_none(1.0 / float(exit_rate)) if exit_rate else None,
                    "radiative_lifetime_s": _finite_or_none(1.0 / float(rad)) if rad else None,
                    "single_visit_radiative_branch": float(rad / exit_rate) if exit_rate else None,
                    "single_visit_nonradiative_branch": float(dark / exit_rate) if exit_rate else None,
                }
                for state, exit_rate, rad, dark in zip(network.states, exit_rates, radiative_exit, nonradiative)
            },
            "first_hit_probability": hits,
            "photoluminescence": {
                "total_photons_per_initial_excitation": _finite_or_none(total_photons),
                "resolved_photons_per_initial_excitation": _finite_or_none(resolved_photons),
                "unbounded_event_counts": bool(np.any(np.isinf(counts))),
                "total_photon_flux_s_inverse": total_flux.tolist(),
                "band_photons_per_initial_excitation": {
                    name: _finite_or_none(count) for name, count in band_counts.items()
                },
                "band_photon_flux_s_inverse": {name: flux.tolist() for name, flux in band_flux.items()},
                "lines": lines,
            },
        }


def emission_wavenumber_from_levels(source_ev: float, target_ev: float) -> float:
    """Convert a downhill resolved electronic level spacing to cm⁻¹."""
    energies = _real_array([source_ev, target_ev], "emitting and terminal level energies")
    difference = float(energies[0] - energies[1])
    if not isfinite(difference) or difference <= 0.0:
        raise ValueError("the emitting level must be higher in energy than the terminal level")
    return difference / HARTREE_TO_EV * HARTREE_TO_WAVENUMBER


def broaden_antenna_emission(report: Mapping, wavenumbers_cm_inverse: ArrayLike, *, sigma_cm_inverse: float) -> dict:
    """Apply an area-normalized Gaussian to the integrated resolved photon lines."""
    axis = _real_array(wavenumbers_cm_inverse, "emission grid")
    if axis.ndim != 1 or axis.size < 2 or np.any(axis <= 0) or np.any(np.diff(axis) <= 0):
        raise ValueError("emission grid must be one-dimensional, positive and strictly increasing")
    if (not isinstance(sigma_cm_inverse, Real) or isinstance(sigma_cm_inverse, (bool, np.bool_))
            or not isfinite(sigma_cm_inverse) or sigma_cm_inverse <= 0):
        raise ValueError("sigma_cm_inverse must be a finite positive Gaussian width")
    lines = report["photoluminescence"]["lines"]
    if not lines:
        raise ValueError("spectrum broadening needs at least one resolved emission line")
    density = np.zeros_like(axis)
    for line in lines:
        photons = line["photons_per_initial_excitation"]
        if photons is None:
            raise ValueError("an unbounded emission line requires a finite integration horizon")
        offset = (axis - line["photon_wavenumber_cm_inverse"]) / sigma_cm_inverse
        density += photons / (sqrt(2.0 * pi) * sigma_cm_inverse) * np.exp(-0.5 * offset**2)
    if not np.all(np.isfinite(density)):
        raise FloatingPointError("emission profile exceeds the numerical range")
    sampled_area = 0.5 * np.dot(density[:-1] + density[1:], np.diff(axis))
    resolved = sum(line["photons_per_initial_excitation"] for line in lines)
    return {
        "wavenumbers_cm_inverse": axis.tolist(),
        "gaussian_sigma_cm_inverse": float(sigma_cm_inverse),
        "photon_density_per_cm_inverse_per_initial_excitation": density.tolist(),
        "sampled_photons_per_initial_excitation": _finite_or_none(sampled_area),
        "sampled_area_to_resolved_yield_ratio": _finite_or_none(sampled_area / resolved) if resolved else None,
    }
