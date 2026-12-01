import csv
import json
from math import exp, pi

import numpy as np
import pytest

from pyscf_esd import (
    AntennaPhotophysics, EmissionLine, TransferChannel, Transition,
    diagonalize_soc, emission_wavenumber_from_levels, transform_coupling,
)
from pyscf_esd.antenna_cli import replay_antenna_data
from pyscf_esd.cli import main


def test_prepared_antenna_command_resolves_branching_and_absolute_photon_area(tmp_path):
    wave = np.linspace(15500.0, 15900.0, 1001)
    model = {
        "schema_version": 1,
        "states": {"ligand": 2.05, "acceptor": 1.95, "ground": 0.0},
        "rates": [
            {"source": "ligand", "target": None, "rate_s": 2.0, "kind": "ligand_loss"},
            {"source": "acceptor", "target": "ground", "rate_s": 3.0, "kind": "quenching"},
        ],
        "transfers": [
            {"donor": "ligand", "acceptor": "acceptor", "coupling_ev": [0.0, 1e-8], "fcwd_ev_inverse": 1.5},
        ],
        "emission_lines": [
            {"source": "acceptor", "target": "ground", "photon_band": "metal", "measured_rate_s": 4.0},
        ],
        "initial": {"ligand": 1.0},
        "times_s": [0.0, 0.2, 1.0],
        "first_hit": {"metal": ["acceptor"]},
        "quantification": {
            "ligand_states": ["ligand"],
            "metal_states": ["acceptor"],
            "intrinsic_initial": {"acceptor": 1.0},
        },
        "spectrum": {"wavenumbers_cm_inverse": wave.tolist(), "sigma_cm_inverse": 10.0},
    }
    archive = tmp_path / "input.json"
    archive.write_text(json.dumps(model), encoding="utf-8")
    output = tmp_path / "antenna"
    assert main(["antenna", str(archive), "--output", str(output), "--no-plots"]) == 0
    report = json.loads((output / "antenna.json").read_text(encoding="utf-8"))
    assert report["plot_status"] == "disabled"
    assert {ref["id"] for ref in report["references"]} == {"jensen1953", "faustino2013"}
    assert "Antenna quantification" in (output / "report.txt").read_text(encoding="utf-8")
    k = 2.0 * pi * 1e-16 * 1.5 / 6.582119569e-16
    expected_hit = k / (k + 2.0)
    expected_yield = expected_hit * 4.0 / 7.0
    assert report["first_hit_probability"]["metal"] == pytest.approx(expected_hit, rel=2e-9)
    assert report["quantification"]["metal_capture_probability_per_ligand_excitation"] == pytest.approx(expected_hit)
    pl = report["photoluminescence"]
    assert pl["total_photons_per_initial_excitation"] == pytest.approx(expected_yield, rel=2e-9)
    assert report["state_decay"]["acceptor"]["single_visit_lifetime_s"] == pytest.approx(1.0 / 7.0)
    assert report["state_decay"]["acceptor"]["single_visit_radiative_branch"] == pytest.approx(4.0 / 7.0)
    assert report["state_decay"]["acceptor"]["nonradiative_exit_rate_s_inverse"] == pytest.approx(3.0)
    assert pl["lines"][0]["vacuum_wavelength_nm"] == pytest.approx(1239.84198 / 1.95)
    expected_at_t = 4.0 * k * (exp(-(k + 2.0) * 0.2) - exp(-7.0 * 0.2)) / (7.0 - (k + 2.0))
    assert pl["lines"][0]["photon_flux_s_inverse"][1] == pytest.approx(expected_at_t, rel=2e-9)
    density = report["spectrum"]["photon_density_per_cm_inverse_per_initial_excitation"]
    assert np.trapz(density, wave) == pytest.approx(expected_yield, rel=2e-9)
    assert report["transitions"][2]["donor_minus_acceptor_ev"] == pytest.approx(0.10)
    with (output / "antenna_transitions.csv").open(encoding="utf-8", newline="") as stream:
        transfer_row = list(csv.DictReader(stream))[2]
    assert float(transfer_row["rate_s_inverse"]) == report["transitions"][2]["rate_s_inverse"]
    with (output / "antenna_resolved_lines.csv").open(encoding="utf-8", newline="") as stream:
        line_row = next(csv.DictReader(stream))
    assert line_row["vacuum_magnetic_rate_s_inverse"] == "NA"
    assert float(line_row["fraction_of_source_radiative_exit_rate"]) == 1.0
    assert float(line_row["radiant_energy_joule_per_initial_excitation"]) == (
        pl["lines"][0]["radiant_energy_joule_per_initial_excitation"]
    )


def test_plot_delivery_respects_optional_matplotlib_and_scalar_input(tmp_path, monkeypatch):
    import pyscf_esd.antenna_plots as plot_module
    from pyscf_esd.antenna_reporting import publish_antenna_report

    report = replay_antenna_data({
        "schema_version": 1,
        "states": ["start"],
        "initial": {"start": 1.0},
        "times_s": [0, 1],
    })

    def missing_matplotlib(*args):
        raise ModuleNotFoundError("missing Matplotlib", name="matplotlib")

    monkeypatch.setattr(plot_module, "write_antenna_plots", missing_matplotlib)
    fallback = tmp_path / "fallback"
    publish_antenna_report(fallback, report)
    payload = json.loads((fallback / "antenna.json").read_text(encoding="utf-8"))
    assert payload["plot_status"] == "matplotlib_unavailable"
    assert (fallback / "antenna_time_populations.csv").is_file()
    with pytest.raises(ValueError, match="required for --plots"):
        publish_antenna_report(tmp_path / "strict", report, plots=True)
    assert not (tmp_path / "strict").exists()


def test_soc_to_transfer_and_radiative_kinetics_with_harmonic_input():
    donor = diagonalize_soc([2.1], [[0]])
    metal = diagonalize_soc([2.1, 2.1], [[0, 0.1j], [-0.1j, 0]])
    assert metal.energies_ev == pytest.approx([2.0, 2.2])
    assert metal.projector_weights([0]) == pytest.approx([0.5, 0.5])
    coupling = transform_coupling([[2e-8], [0.]], initial=donor, final=metal)[0, 0]
    assert abs(coupling) ** 2 == pytest.approx(2e-16, rel=1e-8, abs=0)
    ground = diagonalize_soc([0.0], [[0.0]])
    electric = transform_coupling([[[0.01j, 0, 0], [0.0, 0.0, 0.0]]], initial=metal, final=ground)[0, 0]
    magnetic = transform_coupling([[[0.0, 1.0, 0], [0.0, 0.0, 0.0]]], initial=metal, final=ground)[0, 0]
    width_ev = 0.1
    width_cm = emission_wavenumber_from_levels(width_ev, 0.0)
    output = replay_antenna_data({
        "schema_version": 1,
        "states": {"ligand": 2.1, "metal": 2.0, "ground": 0.0},
        "transfers": [{
            "donor": "ligand", "acceptor": "metal", "coupling_ev": [coupling.real, coupling.imag],
            "harmonic": {
                "donor_frequencies_hartree": [], "acceptor_frequencies_hartree": [],
                "broadening": {"kind": "gaussian", "width_cm_inverse": width_cm},
                "method": "explicit",
            },
        }],
        "emission_lines": [{
            "source": "metal", "target": "ground",
            "electric_moment_ea0": [[moment.real, moment.imag] for moment in electric],
            "magnetic_moment_mu_b": [[moment.real, moment.imag] for moment in magnetic],
        }],
        "initial": {"ligand": 1.0},
        "times_s": [0.0, 1.0],
    })
    density = exp(-0.5) / (np.sqrt(2 * pi) * width_ev)
    transfer = output["transitions"][0]
    assert transfer["fcwd_ev_inverse"] == pytest.approx(density, rel=1e-9)
    assert transfer["rate_s_inverse"] == pytest.approx(2.0 * pi * 2e-16 * density / 6.582119569e-16, rel=2e-9)
    line = output["photoluminescence"]["lines"][0]
    assert line["vacuum_electric_rate_s_inverse"] > 0
    assert line["vacuum_magnetic_rate_s_inverse"] > 0
    assert output["photoluminescence"]["total_photons_per_initial_excitation"] == pytest.approx(1.0)


def test_antenna_checks_signed_gap_and_prevents_double_counting():
    states = {"ligand": 1.0, "metal": 1.1}
    with pytest.raises(ValueError, match="donor minus acceptor"):
        AntennaPhotophysics(states, transfers=[TransferChannel("ligand", "metal", 1e-8, 1., gap_ev=0.1)])
    with pytest.raises(ValueError, match="one prepared rate"):
        AntennaPhotophysics(
            states, rates=[Transition("ligand", "metal", 1.0, "ligand_to_metal")],
            transfers=[TransferChannel("ligand", "metal", 1e-8, 1.)],
        )
    with pytest.raises(ValueError, match="same photons twice"):
        AntennaPhotophysics(
            states, rates=[Transition("metal", None, 3.0, "radiative", "metal")],
            emission_lines=[EmissionLine("metal", None, 16000.0, photon_band="metal", measured_rate_s=3.0)],
        )


def test_tanner_eu_tta_relative_transfer_rate_reproduces_published_model():
    # Tanner et al. 2022, Table 2 and Eq. 9b. For these two E1–E1
    # channels the shared donor strength, medium and distance cancel.
    channels = [
        TransferChannel("S1", "5D1", np.sqrt(7.2e-10) / 22231.0, 0.551),
        TransferChannel("S1", "5D2", np.sqrt(1.32e-6) / 23481.0, 1.335),
    ]
    observed_ratio = channels[1].rate_s_inverse / channels[0].rate_s_inverse
    published_calculated_ratio = 4.26e7 / 1.071e4
    assert observed_ratio == pytest.approx(published_calculated_ratio, rel=0.002)
