"""Compare supplied donor and acceptor energies with the empirical Latva screen."""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
import re

from .spectral_properties import HARTREE_TO_EV, HARTREE_TO_WAVENUMBER


_LATVA_GAP_CM_INVERSE = 1850.0
_NORMALIZED_SYMBOLS = str.maketrans("⁵₄³⁺", "543+")


def _label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value.strip()


def _energy(value, field):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative in cm^-1")
    return float(value)


def _normalized(label):
    return re.sub(r"[\s^(){}]", "", label.translate(_NORMALIZED_SYMBOLS)).casefold()


def diagnose_antenna_alignment(
    *,
    ion: str,
    ligand_triplet_cm_inverse: float,
    metal_levels_cm_inverse: Mapping[str, float],
    energy_reference: str,
    ligand_triplet_label: str = "Ligand T1",
    reference_ids: Sequence[str] = (),
) -> dict:
    """Compute signed donor-minus-acceptor gaps for common-reference levels.

    An empirical threshold is attached only to the Tb(III) 5D4 row.
    Level ordering describes the supplied energy data only. Electronic
    coupling and vibrational overlap are needed to evaluate rates.
    """
    ion = _label(ion, "ion")
    ligand_name = _label(ligand_triplet_label, "ligand_triplet_label")
    reference = _label(energy_reference, "energy_reference")
    ligand_energy = _energy(ligand_triplet_cm_inverse, "ligand_triplet_cm_inverse")
    if isinstance(reference_ids, str) or not isinstance(reference_ids, Sequence):
        raise ValueError("reference_ids must be an array of bibliography IDs")
    ids = tuple(_label(key, "reference ID") for key in reference_ids)
    if not isinstance(metal_levels_cm_inverse, Mapping) or not metal_levels_cm_inverse:
        raise ValueError("metal_levels_cm_inverse must map one or more states to energies in cm^-1")

    rows = []
    seen = set()
    terbium = _normalized(ion) in ("tbiii", "tb3+", "tb+3")
    for name, value in metal_levels_cm_inverse.items():
        name = _label(name, "metal state")
        if name in seen:
            raise ValueError(f"duplicate metal state: {name!r}")
        seen.add(name)
        energy = _energy(value, name)
        gap = ligand_energy - energy
        status = None
        if terbium and _normalized(name) == "5d4":
            if gap < _LATVA_GAP_CM_INVERSE:
                status = "below_empirical_threshold"
            elif gap == _LATVA_GAP_CM_INVERSE:
                status = "at_empirical_threshold"
            else:
                status = "above_empirical_threshold"
        direction = "downhill" if gap > 0 else "uphill" if gap < 0 else "isoenergetic"
        rows.append({
            "state": name, "energy_cm_inverse": energy, "gap_cm_inverse": gap,
            "gap_ev": gap / HARTREE_TO_WAVENUMBER * HARTREE_TO_EV,
            "forward_energy_order": direction, "latva_status": status,
        })
    applicable = any(row["latva_status"] is not None for row in rows)
    if applicable:
        interpretation = (
            "Latva et al. associated a Tb(III) 5D4 gap below approximately 1850 cm^-1 "
            "with back transfer and lower yield in their aqueous chelate series. "
            "Use the threshold as an empirical screen. Coupling, vibrational overlap "
            "and competing rates are needed for quantitative predictions."
        )
    else:
        interpretation = (
            "These are level-specific energy gaps. The empirical 1850 cm^-1 benchmark "
            "from Latva et al. applies to Tb(III) 5D4 in their aqueous chelate series. "
            "Coupling, vibrational overlap and competing rates determine channel yields."
        )
    return {
        "ion": ion, "ligand_triplet_label": ligand_name,
        "ligand_triplet_cm_inverse": ligand_energy, "energy_reference": reference,
        "levels": rows, "latva_threshold_cm_inverse": _LATVA_GAP_CM_INVERSE if applicable else None,
        "interpretation": interpretation, "reference_ids": list(dict.fromkeys(("latva1997", *ids))),
    }
