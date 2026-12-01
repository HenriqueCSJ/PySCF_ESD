import json
from math import exp

import pytest

from pyscf_esd import AntennaKinetics, Transition, quantify_antenna
from pyscf_esd.cli import main


def _reversible_network():
    return AntennaKinetics(("L", "A", "B"), (
        Transition("L", "A", 6.0, "transfer"), Transition("L", "B", 1.0, "transfer"),
        Transition("L", None, 1.0, "ligand_loss"), Transition("A", "L", 3.0, "transfer"),
        Transition("A", None, 1.0, "radiative", "a"), Transition("B", None, 1.0, "radiative", "b"),
        Transition("B", None, 1.0, "metal_quenching"),
    ))


def test_reversible_capture_is_distinct_from_transfer_counts_and_direct_yield_ratio():
    model = _reversible_network()
    result = quantify_antenna(
        model, {"L": 1.0}, ligand_states="L", metal_states=("A", "B"), donor_states="L",
        intrinsic_initial={"A": 0.5, "B": 0.5},
    )
    assert result["first_metal_entry_per_ligand_excitation"] == pytest.approx({"A": 3 / 4, "B": 1 / 8})
    assert result["metal_capture_probability_per_ligand_excitation"] == pytest.approx(7 / 8)
    assert result["direct_ligand_metal_events_per_absorbed_photon"] == pytest.approx(
        {"forward": 2, "back": 9 / 7, "net": 5 / 7},
    )
    assert result["metal_photons_per_ligand_excitation"] == pytest.approx(4 / 7)
    assert result["metal_photons_per_direct_metal_excitation"] == pytest.approx(33 / 56)
    assert result["metal_photons_conditional_on_first_metal_entry_from_ligand"] == pytest.approx(32 / 49)
    assert result["ligand_to_direct_metal_yield_ratio"] == pytest.approx(32 / 33)
    budget = result["terminal_budget_per_absorbed_photon"]
    assert budget["nonradiative_exit_by_kind"] == pytest.approx({"ligand_loss": 2 / 7, "metal_quenching": 1 / 7})
    assert budget["radiative_exit"] == pytest.approx(4 / 7)
    assert budget["remaining_or_trapped"] == pytest.approx(0.)
    assert model.first_hit_probability("B", {"L": 1.0}) == pytest.approx(2 / 7)


def test_capture_report_supports_mixed_absorption_and_finite_time():
    model = _reversible_network()
    result = quantify_antenna(
        model, {"L": 0.5, "A": 0.5}, ligand_states=["L"], metal_states=["A", "B"],
        intrinsic_initial={"B": 1}, horizon_s=0.1,
    )
    factor = 1 - exp(-0.8)
    assert result["first_metal_entry_per_absorbed_photon"] == pytest.approx(
        {"A": 0.5 + (3 / 8) * factor, "B": factor / 16},
    )
    assert result["first_metal_entry_per_ligand_excitation"] == pytest.approx({"A": 0.75 * factor, "B": factor / 8})
    assert result["metal_photons_conditional_on_first_metal_entry_from_ligand"] is None

    direct_b = quantify_antenna(
        model, {"L": 1.0}, ligand_states="L", metal_states=["A", "B"], intrinsic_initial={"B": 1.0},
    )
    assert direct_b["ligand_to_direct_metal_yield_ratio"] == pytest.approx(8 / 7)
    assert direct_b["metal_capture_probability_per_ligand_excitation"] == pytest.approx(7 / 8)


def test_brightness_uses_absolute_absorptivity_and_state_resolved_yield():
    result = quantify_antenna(
        _reversible_network(), {"L": 1}, ligand_states="L", metal_states=["A", "B"],
        excitation_scan={
            "wavelength_nm": [330, 350, 400],
            "molar_absorptivity_l_mol_inverse_cm_inverse": {
                "L": [57000, 100, 0], "B": [0, 100, 0],
            },
        },
    )["excitation_spectrum"]
    epsilon = result["molar_absorptivity_l_mol_inverse_cm_inverse"]
    assert epsilon == pytest.approx([57000, 200, 0])
    assert result["metal_brightness_l_mol_inverse_cm_inverse"] == pytest.approx(
        [57000 * 4 / 7, 100 * (4 / 7 + 0.5), 0],
    )
    assert result["metal_photons_per_absorbed_photon"][:2] == pytest.approx([4 / 7, (4 / 7 + 0.5) / 2])
    assert result["metal_photons_per_absorbed_photon"][2] is None
    assert result["initial_state_fractions_per_absorbed_photon"]["B"] == [0, 0.5, None]


def test_antenna_cli_can_analyze_measured_lifetimes_without_a_network(tmp_path):
    model = tmp_path / "eu-gd.json"
    model.write_text(json.dumps({
        "schema_version": 1,
        "experiment": {
            "donor_transfer": {
                "paired_lifetime_s": 65.4e-12, "reference_lifetime_s": 1.2e-6,
                "paired_sigma_s": 0.2e-12, "reference_sigma_s": 0.01e-6,
            },
            "metal_decay": {"lifetime_s": 0.80e-3, "intrinsic_quantum_yield": 0.64},
            "sensitization": {
                "ligand_excited_metal_quantum_yield": 0.48,
                "directly_excited_metal_quantum_yield": 0.64,
            },
        },
    }), encoding="utf-8")
    output = tmp_path / "result"
    assert main(["antenna", str(model), "--output", str(output)]) == 0
    experiment = json.loads((output / "antenna.json").read_text(encoding="utf-8"))["experiment"]
    assert experiment["donor_transfer"]["rate_s"] == pytest.approx(1.5289686544e10)
    assert experiment["metal_decay"]["radiative_rate_s"] == pytest.approx(800.0)
    assert experiment["metal_decay"]["nonradiative_rate_s"] == pytest.approx(450.0)
    assert experiment["sensitization"]["efficiency"] == pytest.approx(0.75)
    summary = (output / "report.txt").read_text(encoding="utf-8")
    assert "(1.5290 ± 0.0047)e+10 s^-1" in summary
    assert (output / "antenna_experiment.csv").is_file()
    assert not list(output.glob("*.png"))


def test_measured_brightness_is_a_standalone_antenna_replay():
    from pyscf_esd.antenna_cli import replay_antenna_data

    report = replay_antenna_data({
        "schema_version": 1,
        "experiment": {"brightness": {
            "wavelength_nm": 330,
            "molar_absorptivity_l_mol_inverse_cm_inverse": 57000,
            "metal_quantum_yield": 0.44,
        }},
    })
    assert report["experiment"]["brightness"]["brightness_l_mol_inverse_cm_inverse"] == pytest.approx(25080)
