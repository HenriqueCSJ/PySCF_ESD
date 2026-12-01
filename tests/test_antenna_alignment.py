from io import StringIO
import csv
import json

import pytest

from pyscf_esd import diagnose_antenna_alignment
from pyscf_esd.antenna_cli import replay_antenna_data
from pyscf_esd.cli import main


def test_latva_screen_applies_only_to_trivalent_terbium_emitter():
    levels = {"⁵D₄": 20400, "5D3": 26100}
    supplied = dict(metal_levels_cm_inverse=levels, energy_reference="Excitation origins")
    result = diagnose_antenna_alignment(ion="Tb³⁺", ligand_triplet_cm_inverse=21229, **supplied)
    emitter, higher = result["levels"]
    assert emitter["gap_cm_inverse"] == pytest.approx(829.0)
    assert emitter["latva_status"] == "below_empirical_threshold"
    assert higher["forward_energy_order"] == "uphill"
    assert higher["latva_status"] is None
    assert result["latva_threshold_cm_inverse"] == 1850.0

    boundary = diagnose_antenna_alignment(ion="Tb(III)", ligand_triplet_cm_inverse=22250, **supplied)
    assert boundary["levels"][0]["latva_status"] == "at_empirical_threshold"
    above = diagnose_antenna_alignment(ion="Tb3+", ligand_triplet_cm_inverse=23000, **supplied)
    assert above["levels"][0]["latva_status"] == "above_empirical_threshold"

    europium = diagnose_antenna_alignment(
        ion="Eu(III)", ligand_triplet_cm_inverse=21000,
        metal_levels_cm_inverse={"5D0": 17300, "5D2": 21500}, energy_reference="Excitation origins",
    )
    assert europium["latva_threshold_cm_inverse"] is None
    assert [row["gap_cm_inverse"] for row in europium["levels"]] == [3700.0, -500.0]
    assert all(row["latva_status"] is None for row in europium["levels"])


def test_alignment_bibliography_and_html_from_published_tb_example(tmp_path):
    model = {
        "schema_version": 1,
        "conditions": {"sample": "3-Tb with 7-Gd reference"},
        "energy_alignment": {
            "ion": "Tb(III)", "metal_levels_cm_inverse": {"5D4": 20400},
            "ligand_triplet_cm_inverse": 21229,
            "energy_reference": "Excitation origins. Ligand triplet from the 7-Gd 0-phonon band at 77 K.",
            "reference_ids": ["tubau2024"],
        },
        "references": [{
            "id": "tubau2024", "title": "Slow magnetic relaxation and luminescence in β-diketonates",
            "citation": "Tubau et al. · J. Mater. Chem. C (2024)",
            "url": "10.1039/D4TC00902A",
        }],
    }
    source = tmp_path / "tb.json"
    source.write_text(json.dumps(model), encoding="utf-8")
    destination = tmp_path / "readable"
    assert main(["antenna", str(source), "--output", str(destination), "--no-plots"]) == 0
    exact = json.loads((destination / "antenna.json").read_text(encoding="utf-8"))
    assert exact["energy_alignment"]["levels"][0]["gap_cm_inverse"] == 829.0
    assert [paper["id"] for paper in exact["references"]] == ["latva1997", "tubau2024"]
    assert exact["references"][1]["scope"] == "data"
    assert "energy_alignment" in exact["references"][1]["sections"]
    page = (destination / "report.html").read_text(encoding="utf-8")
    assert "829" in page
    assert "https://doi.org/10.1016/S0022-2313(97)00113-0" in page
    assert "https://doi.org/10.1039/D4TC00902A" in page
    summary = (destination / "report.txt").read_text(encoding="utf-8")
    assert "829" in summary and "below empirical threshold" in summary
    assert "https://doi.org/10.1016/S0022-2313(97)00113-0" in summary
    assert "https://doi.org/10.1039/D4TC00902A" in summary
    rows = csv.DictReader(StringIO((destination / "antenna_energy_alignment.csv").read_text(encoding="utf-8")))
    assert float(next(rows)["gap_cm_inverse"]) == 829.0


def test_alignment_rejects_unknown_source_ids_and_unsafe_links():
    reference = {"id": "paper", "title": "Example paper", "url": "javascript:alert(0)"}
    model = {
        "schema_version": 1,
        "references": [reference],
        "energy_alignment": {
            "ion": "Tb(III)", "metal_levels_cm_inverse": {"5D4": 20400},
            "ligand_triplet_cm_inverse": 21229,
            "energy_reference": "Common ground reference", "reference_ids": ["unlisted"],
        },
    }
    with pytest.raises(ValueError, match="DOI or HTTPS"):
        replay_antenna_data(model)
    reference["url"] = "https://doi.org/10.1039/D4TC00902A"
    with pytest.raises(ValueError, match="unknown bibliography ID"):
        replay_antenna_data(model)
