"""Assess one-dimensional vibrational energy corrections from sampled surfaces."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike

from .anharmonic_dvr import solve_dvr


@dataclass(frozen=True)
class EnergyModeAssessment:
    """A native mode's proposed corrections in Hartree, with screening evidence."""

    mode: int
    harmonic_frequency_hartree: float
    status: str
    ground_shift_hartree: float | None
    effective_spacing_hartree: float | None
    diagnostics: dict


def _bond_screen(xyz, center, protected_bonds, threshold):
    bonds = np.asarray(protected_bonds)
    if not bonds.size:
        return {"protected_bonds": [], "maximum_fractional_bond_change": None, "bond_distortions": []}
    if (
        bonds.ndim != 2 or bonds.shape[1] != 2 or bonds.dtype.kind not in "iu"
        or (bonds < 0).any() or (bonds >= xyz.shape[1]).any()
        or (bonds[:, 0] == bonds[:, 1]).any()
    ):
        raise ValueError("protected_bonds must contain distinct zero-based atom index pairs")
    bonds = np.unique(np.sort(bonds, axis=1), axis=0)
    distances = np.linalg.norm(xyz[:, bonds[:, 0]] - xyz[:, bonds[:, 1]], axis=2)
    if not np.isfinite(distances).all() or (distances <= 0).any():
        raise ValueError("protected bond distances must be finite and strictly positive")
    relative = distances / distances[center] - 1
    maximum = float(np.abs(relative).max())
    points, indices = np.nonzero(np.abs(relative) > threshold)
    return {
        "protected_bonds": bonds.tolist(),
        "maximum_fractional_bond_change": maximum,
        "bond_distortions": [
            {
                "sample_index": int(row),
                "atoms": bonds[col].tolist(),
                "reference_distance": float(distances[center, col]),
                "sample_distance": float(distances[row, col]),
                "fractional_change": float(relative[row, col]),
            }
            for row, col in zip(points, indices, strict=True)
        ],
    }


def _dvr_levels(radius, points, rms, frequency, linear, cubic, quartic):
    axis = np.linspace(-radius, radius, points + 2)[1:-1]
    q = axis * rms
    harmonic = linear * q + 0.5 * (frequency * q)**2
    residual = cubic * axis**3 + quartic * axis**4
    reference = solve_dvr(q, harmonic, boundary="dirichlet", n_levels=3)
    model = solve_dvr(q, harmonic + residual, boundary="dirichlet", n_levels=3)
    differences = model.energies_hartree - reference.energies_hartree
    correction = differences[[0, 1]] - np.array([0.0, differences[0]])
    walls = 0.5 * (frequency * rms * radius)**2 + quartic * radius**4
    lowest_wall = walls - abs(linear * rms * radius + cubic * radius**3)
    return correction, np.diff(model.energies_hartree), float(lowest_wall - model.energies_hartree[1])


def assess_anharmonic_energy_mode(
    mode: int,
    harmonic_frequency_hartree: float,
    rms_coordinates: ArrayLike,
    potential_hartree: ArrayLike,
    geometries: ArrayLike,
    *,
    protected_bonds: ArrayLike,
    held_out: ArrayLike,
    tracking_passed: ArrayLike | None = None,
    linear_hartree_per_mass_weighted_au: float = 0.0,
    max_relative_bond_change: float = 0.10,
    grid_points: int = 192,
) -> EnergyModeAssessment:
    """Fit a cubic/quartic residual in a constant-mass coordinate, or retain the mode harmonically.

    Sample coordinates are signed multiples of the harmonic vacuum RMS,
    including zero and points on both sides. Supply actual Cartesian sample
    geometries in one consistent length unit and a Boolean mask of independent
    withheld energies inside the fit domain. Protected bonds are those expected
    to stay near their reference length along this motion. An empty list means
    no bond-length check was requested, for example for an intentional stretch.
    """
    scalars = (harmonic_frequency_hartree, linear_hartree_per_mass_weighted_au, max_relative_bond_change)
    if (
        not isinstance(mode, Integral) or isinstance(mode, bool) or mode < 0
        or not all(np.ndim(value) == 0 and np.isrealobj(value) and np.isfinite(value) for value in scalars)
        or harmonic_frequency_hartree <= 0 or not 0 < max_relative_bond_change < 1
    ):
        raise ValueError("use a zero-based mode, positive frequency, finite slope and bond threshold in (0, 1)")
    if not isinstance(grid_points, Integral) or isinstance(grid_points, bool) or grid_points < 16:
        raise ValueError("grid_points must be an integer of at least 16")
    if not all(np.isrealobj(values) for values in (rms_coordinates, potential_hartree, geometries)):
        raise ValueError("sample coordinates, energies and geometries must be real")
    axis, energies, xyz = (np.asarray(values, dtype=float) for values in (rms_coordinates, potential_hartree, geometries))
    withheld = np.asarray(held_out)
    if (
        axis.ndim != 1 or axis.size < 4 or energies.shape != axis.shape
        or xyz.ndim != 3 or xyz.shape[0] != axis.size or xyz.shape[1] == 0 or xyz.shape[2] != 3
        or not np.isfinite(axis).all() or not np.isfinite(xyz).all()
        or np.unique(axis).size != axis.size or not np.any(axis == 0)
        or withheld.shape != axis.shape or withheld.dtype.kind != "b" or not withheld.any()
    ):
        raise ValueError("invalid scan samples, geometries or independent held-out mask")
    center = int(np.flatnonzero(axis == 0)[0])
    training = ~withheld
    if withheld[center] or not axis[training].min() < 0 < axis[training].max():
        raise ValueError("the reference and training samples on both sides are required")
    if axis[withheld].min() <= axis[training].min() or axis[withheld].max() >= axis[training].max():
        raise ValueError("withheld samples must lie inside the training domain")
    if tracking_passed is not None:
        tracked = np.asarray(tracking_passed)
        if tracked.shape != axis.shape or tracked.dtype.kind != "b":
            raise ValueError("tracking_passed must supply one Boolean per sample")
    else:
        tracked = None

    diagnostics = _bond_screen(xyz, center, protected_bonds, float(max_relative_bond_change))
    diagnostics["max_relative_bond_change"] = float(max_relative_bond_change)
    diagnostics["held_out_indices"] = np.flatnonzero(withheld).tolist()
    diagnostics["tracking_supplied"] = tracked is not None
    diagnostics["untracked_samples"] = [] if tracked is None else np.flatnonzero(~tracked).tolist()
    frequency = float(harmonic_frequency_hartree)

    def retain(status):
        return EnergyModeAssessment(int(mode), frequency, status, None, None, diagnostics)

    if diagnostics["bond_distortions"]:
        return retain("bond_geometry_distorted")
    if diagnostics["untracked_samples"]:
        return retain("electronic_tracking_failed")
    if not np.isfinite(energies).all():
        raise ValueError("qualified scan energies must be finite")

    rms = np.sqrt(0.5 / frequency)
    linear = float(linear_hartree_per_mass_weighted_au)
    q = rms * axis
    residual = energies - energies[center] - linear * q - 0.5 * (frequency * q)**2
    design = np.column_stack((axis**3, axis**4))
    coefficient, _, rank, _ = np.linalg.lstsq(design[training], residual[training], rcond=None)
    if rank != 2:
        return retain("fit_rank_deficient")
    validation = residual[withheld] - design[withheld] @ coefficient
    held_error = float(np.max(np.abs(validation)))
    harmonic_error = float(np.max(np.abs(residual[withheld])))
    diagnostics["held_out_error_hartree"] = held_error
    diagnostics["held_out_harmonic_error_hartree"] = harmonic_error
    if held_error >= harmonic_error:
        return retain("fit_did_not_improve_harmonic")

    radius = min(float(-axis[training].min()), float(axis[training].max()))
    corrections, spacings, wall = _dvr_levels(radius, grid_points, rms, frequency, linear, *coefficient)
    coarse, _, _ = _dvr_levels(radius, max(8, grid_points // 2), rms, frequency, linear, *coefficient)
    inner, _, inner_wall = _dvr_levels(radius * 0.875, grid_points, rms, frequency, linear, *coefficient)
    grid_error = float(np.max(np.abs(corrections - coarse)))
    wall_error = float(np.max(np.abs(corrections - inner)))
    effective_spacing = float(frequency + corrections[1])
    diagnostics.update(
        cubic_hartree_per_rms_cubed=float(coefficient[0]),
        quartic_hartree_per_rms_fourth=float(coefficient[1]),
        domain_radius_rms=radius,
        ground_shift_hartree=float(corrections[0]),
        effective_spacing_hartree=effective_spacing,
        dvr_spacings_hartree=spacings.tolist(),
        grid_change_hartree=grid_error,
        domain_change_hartree=wall_error,
        lowest_wall_minus_first_excited_hartree=wall,
    )
    if min(wall, inner_wall, effective_spacing) <= 0:
        return retain("insufficient_spatial_support")
    if np.max(np.abs(corrections)) <= held_error + grid_error + wall_error:
        return retain("correction_below_resolution")
    return EnergyModeAssessment(int(mode), frequency, "qualified", float(corrections[0]), effective_spacing, diagnostics)
