import json
from pathlib import Path

import numpy as np
import pytest

from pyscf_esd.anharmonic_energy import assess_anharmonic_energy_mode


_RADII = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
_WITHHELD = np.abs(_RADII) == 2.0
_OMEGA = 0.003


def _assess(potential, geometries, **options):
    return assess_anharmonic_energy_mode(
        0, _OMEGA, _RADII, potential, geometries,
        protected_bonds=[(0, 1)], held_out=_WITHHELD, **options,
    )


def test_qualified_fit_on_bond_preserving_path():
    angles = 0.15 * _RADII
    geometries = np.zeros((_RADII.size, 2, 3))
    geometries[:, 1, 0] = np.cos(angles)
    geometries[:, 1, 1] = np.sin(angles)
    potential = -100 + _OMEGA * _RADII**2 / 4 + 0.0002 * _RADII**4

    result = _assess(potential, geometries)

    assert result.status == "qualified"
    assert result.ground_shift_hartree > 0
    assert result.effective_spacing_hartree > _OMEGA
    assert result.diagnostics["maximum_fractional_bond_change"] < 1e-14
    assert result.diagnostics["held_out_error_hartree"] < 1e-12


def test_tmc_bond_distortion_replay_keeps_harmonic():
    archive = Path(__file__).resolve().parents[1] / "docs/benchmarks/tmcyt/nonradiative-cam-b3lyp.json"
    data = json.loads(archive.read_text(encoding="utf-8"))["s0_mode_2_bond_geometry"]
    center = np.asarray(data["reference_coordinates_bohr"])
    displacement = np.asarray(data["displacement_at_positive_one_rms_bohr"])
    radii = np.array([-4.0, -2.5, -1.0, 0.0, 1.0, 2.5, 4.0])
    geometries = center + radii[:, None, None] * displacement

    result = assess_anharmonic_energy_mode(
        1, 0.0005700404627354985, radii, np.zeros_like(radii), geometries,
        protected_bonds=[(0, 1)], held_out=np.abs(radii) == 2.5,
    )

    lengths = np.linalg.norm(geometries[:, 1] - geometries[:, 0], axis=1)
    assert result.status == "bond_geometry_distorted"
    assert result.effective_spacing_hartree is None
    assert result.ground_shift_hartree is None
    assert result.diagnostics["maximum_fractional_bond_change"] == pytest.approx(
        max(data["length_at_signed_rms_angstrom"].values()) / data["reference_length_angstrom"] - 1,
    )
    assert [d["sample_index"] for d in result.diagnostics["bond_distortions"]] == [0, 1, 5, 6]
    assert lengths[4] / lengths[3] - 1 < 0.05


def test_lost_electronic_branch_and_unresolved_fit_stay_harmonic():
    geom = np.zeros((_RADII.size, 2, 3))
    geom[:, 1, 0] = 1.0
    potential = _OMEGA * _RADII**2 / 4
    tracked = np.ones(len(_RADII), dtype=bool)
    tracked[0] = False
    potential[0] = np.nan
    lost_root = _assess(potential, geom, tracking_passed=tracked)
    assert lost_root.status == "electronic_tracking_failed"
    assert lost_root.diagnostics["untracked_samples"] == [0]
    potential[0] = _OMEGA * _RADII[0]**2 / 4
    harmonic = _assess(potential, geom)
    assert harmonic.status in {"fit_did_not_improve_harmonic", "correction_below_resolution"}
    assert harmonic.effective_spacing_hartree is None
