"""Bibliographic context for calculated channels and supplied antenna data."""

import re
from urllib.parse import urlsplit


_PAPERS = {
    "latva1997": (
        "Correlation between the lowest triplet state energy level of the ligand and lanthanide(III) luminescence quantum yield",
        "Latva et al. · J. Lumin. 75, 149–169 (1997)",
        "https://doi.org/10.1016/S0022-2313(97)00113-0",
    ),
    "jensen1953": (
        "Markoff chains as an aid in the study of Markoff processes",
        "Jensen · Skand. Aktuarietidskr. 36, 87–91 (1953)",
        "https://doi.org/10.1080/03461238.1953.10419459",
    ),
    "faustino2013": (
        "Measurement and model calculation of the temperature dependence of ligand-to-metal energy transfer rates in lanthanide complexes",
        "Faustino et al. · J. Lumin. 137, 269–273 (2013)",
        "https://doi.org/10.1016/j.jlumin.2013.01.008",
    ),
    "tanner2022": (
        "Energy Transfer Mechanism and Quantitative Modeling of Rate from an Antenna to a Lanthanide Ion",
        "Tanner et al. · J. Phys. Chem. A (2022)",
        "https://doi.org/10.1021/acs.jpca.2c03965",
    ),
    "peng2010": (
        "Vibration correlation function formalism of radiative and non-radiative rates for complex molecules",
        "Peng et al. · Chem. Phys. 370, 215–222 (2010)",
        "https://doi.org/10.1016/j.chemphys.2010.03.004",
    ),
    "dodson2012": (
        "Magnetic dipole and electric quadrupole transitions in the trivalent lanthanide series",
        "Dodson & Zia · Phys. Rev. B 86, 125102 (2012)",
        "https://doi.org/10.1103/PhysRevB.86.125102",
    ),
    "miyazaki2024": (
        "Full Picture of Energy Transfer in a Trivalent Europium Complex with Bidentate β-Diketonate Ligand",
        "Miyazaki et al. · J. Phys. Chem. Lett. 15, 10718–10724 (2024)",
        "https://doi.org/10.1021/acs.jpclett.4c02417",
    ),
    "werts2002": (
        "The emission spectrum and the radiative lifetime of Eu³⁺ in luminescent lanthanide complexes",
        "Werts et al. · Phys. Chem. Chem. Phys. 4, 1542–1548 (2002)",
        "https://doi.org/10.1039/B107770H",
    ),
    "aebischer2009": (
        "Intrinsic quantum yields and radiative lifetimes of lanthanide tris(dipicolinates)",
        "Aebischer et al. · Phys. Chem. Chem. Phys. 11, 1346–1353 (2009)",
        "https://doi.org/10.1039/B816131C",
    ),
    "akl_brightness": (
        "Comprehensive Photophysical and Nonlinear Spectroscopic Study of Thioanisolyl-Picolinate Triazacyclononane Lanthanide Complexes",
        "Akl et al. · Eur. J. Inorg. Chem. 27, e202300785 (2024)",
        "https://doi.org/10.1002/ejic.202300785",
    ),
    "nist_lines": (
        "Atomic spectroscopy. Spectral lines, transition probabilities and line strengths",
        "NIST · Atomic Spectroscopy Compendium",
        "https://www.nist.gov/pml/atomic-spectroscopy-compendium-basic-ideas-notation-data-and-formulas/atomic-spectroscopy",
    ),
    "gum2008": (
        "Evaluation of measurement data. Guide to the expression of uncertainty in measurement",
        "JCGM 100:2008 · Section 5",
        "https://doi.org/10.59161/JCGM100-2008E",
    ),
}
_SECTIONS = {"data", "energy_alignment", "kinetics", "transfer", "emission", "brightness", "experiment", "branching"}
_DOI = re.compile(r"10\.\d{4,9}/[^\s]+", re.IGNORECASE)


def _bibliographic_record(key, sections, scope="method"):
    title, citation, url = _PAPERS[key]
    return {"id": key, "title": title, "citation": citation, "url": url, "sections": list(sections), "scope": scope}


def _https_link(value):
    if not isinstance(value, str):
        raise ValueError("a reference URL must be a DOI or HTTPS link")
    value = value.strip()
    if _DOI.fullmatch(value):
        value = "https://doi.org/" + value
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or url.username or url.password
            or any(character.isspace() or ord(character) < 32 for character in value)):
        raise ValueError("a reference URL must be a DOI or HTTPS link without credentials")
    return value


def antenna_references(report, supplied=()):
    """Collect applicable methods and explicitly declared sources, without network access."""
    result = {}
    alignment = report.get("energy_alignment")
    if alignment:
        result["latva1997"] = _bibliographic_record("latva1997", ["energy_alignment"])
    if "states" in report:
        result["jensen1953"] = _bibliographic_record("jensen1953", ["kinetics"])
    events = report.get("transitions", ())
    if any(row.get("rate_origin") == "golden_rule" for row in events):
        result["faustino2013"] = _bibliographic_record("faustino2013", ["transfer"])
        methods = {row.get("vibrational_density", {}).get("method") for row in events}
        if "normalized_sampled_overlap" in methods:
            result["tanner2022"] = _bibliographic_record("tanner2022", ["transfer"])
        if "harmonic" in methods:
            result["peng2010"] = _bibliographic_record("peng2010", ["transfer"])
    optical = report.get("photoluminescence", {}).get("lines", ())
    if any(line.get("rate_origin") == "transition_strength" for line in optical):
        result["nist_lines"] = _bibliographic_record("nist_lines", ["emission"])
    if any(line.get("vacuum_magnetic_rate_s_inverse") is not None for line in optical):
        result["dodson2012"] = _bibliographic_record("dodson2012", ["emission"])
    experiment = report.get("experiment", {})
    if "donor_transfer" in experiment or "sensitization" in experiment:
        result["miyazaki2024"] = _bibliographic_record("miyazaki2024", ["experiment"])
    if "metal_decay" in experiment or "sensitization" in experiment:
        result["aebischer2009"] = _bibliographic_record("aebischer2009", ["experiment"])
    if "metal_decay" in experiment:
        result["werts2002"] = _bibliographic_record("werts2002", ["experiment"])
    if "brightness" in experiment or "excitation_spectrum" in report.get("quantification", {}):
        result["akl_brightness"] = _bibliographic_record("akl_brightness", ["brightness"])
    if any(value is not None for estimator in experiment.values()
           for key, value in estimator.items() if "sigma" in key):
        result["gum2008"] = _bibliographic_record("gum2008", ["experiment"])

    if not isinstance(supplied, (tuple, list)):
        raise ValueError("references must be an array")
    declared = set()
    for entry in supplied:
        keys = {"id", "title", "url", "citation", "sections", "scope"}
        if not isinstance(entry, dict) or entry.keys() - keys:
            raise ValueError("reference entries must be objects with bibliography fields")
        key, title, url = (entry.get(field) for field in ("id", "title", "url"))
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
            raise ValueError("reference IDs must contain letters, numbers, underscores, dots or hyphens")
        if not isinstance(title, str) or not title.strip() or key in declared:
            raise ValueError("references need a nonempty title and distinct IDs")
        declared.add(key)
        url = _https_link(url)
        if key in result and result[key]["url"].casefold() != url.casefold():
            raise ValueError(f"reference ID conflicts with the built-in bibliography: {key}")
        sections = entry.get("sections", ["data"])
        citation = entry.get("citation", title)
        scope = entry.get("scope", "data")
        if (not isinstance(sections, list) or not sections
                or any(not isinstance(section, str) or section not in _SECTIONS for section in sections)
                or not isinstance(citation, str) or not citation.strip()
                or not isinstance(scope, str) or scope not in ("method", "data")):
            raise ValueError(f"invalid bibliography fields for reference {key!r}")
        prior = result.get(key, {}).get("sections", ())
        result[key] = {
            "id": key, "title": title.strip(), "citation": citation.strip(), "url": url,
            "sections": list(dict.fromkeys((*prior, *sections))), "scope": scope,
        }

    source = report.get("conditions", {}).get("source")
    if isinstance(source, str) and (source.startswith("https://") or _DOI.fullmatch(source.strip())):
        link = _https_link(source)
        match = next((ref for ref in result.values() if ref["url"].casefold() == link.casefold()), None)
        if match is None:
            paper = next((key for key, (_, _, url) in _PAPERS.items() if url.casefold() == link.casefold()), None)
            if paper:
                result[paper] = _bibliographic_record(paper, ["data"], "data")
            else:
                key = "supplied_source"
                if key in result:
                    raise ValueError("reference ID supplied_source is reserved when conditions.source contains a link")
                result[key] = {
                    "id": key, "title": "Source supplied with the input", "citation": "Input data source",
                    "url": link, "sections": ["data"], "scope": "data",
                }
        else:
            match.update(sections=list(dict.fromkeys((*match["sections"], "data"))), scope="data")
    for key in alignment.get("reference_ids", ()) if alignment else ():
        if key not in result:
            raise ValueError(f"energy alignment refers to an unknown bibliography ID: {key}")
        sections = result[key]["sections"]
        if "energy_alignment" not in sections:
            sections.append("energy_alignment")
    return list(result.values())
