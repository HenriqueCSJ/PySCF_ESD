# Antenna-effect kinetics from prepared rates

Use the kinetics model to evolve populations after absorption of a photon. A
state can represent a ligand excitation, a charge-transfer state or a resolved
lanthanide level. Give each process its own first-order rate in s⁻¹. Forward
transfer, back-transfer, radiative branches and other losses can compete.
The model accepts the electronic and vibrational inputs as prepared rates.

```python
from pyscf_esd import AntennaKinetics, Transition

network = AntennaKinetics(("ligand", "metal"), (
    Transition("ligand", "metal", 2e8, "energy_transfer"),
    Transition("ligand", None, 1e8, "ligand_loss"),
    Transition("metal", None, 800., "radiative", "metal_emission"),
    Transition("metal", None, 200., "quenching"),
))

initial = {"ligand": 1.0}
populations = network.populations([0., 1e-9, 1e-6, 1e-3], initial)
sensitization = network.first_hit_probability("metal", initial)
ligand_pumped_yield = network.photon_yield(initial)
intrinsic_yield = network.photon_yield({"metal": 1.0})
```

Population columns follow `network.states`. A transition to `None` removes
population from the named states. `photoluminescence` evaluates photon flux
per initially absorbed photon from the selected radiative rates.
`transient_absorption` applies signed spectral coefficients to populations.
Integrated transition counts are expected event counts, which may exceed
one in cycles. First-hit probabilities count one visit per excitation.
Specify the initial preparation independently for each excitation condition.

The propagator uses nonnegative uniformization with scaling and squaring.
It handles time points from picoseconds to milliseconds without stepping
through every fast event. This model assumes a time-independent,
incoherent, first-order rate network. In the perturbative regime, a transfer
rate can be prepared from an identified electronic coupling and an
independently computed Franck–Condon weighted density. Different acceptor
multiplets need their own gaps and couplings. [Resolved Eu kinetics](https://doi.org/10.1021/acs.jpclett.4c02417) ·
[Metal-specific Dexter evidence](https://doi.org/10.1021/jacs.9b02792) ·
[Singlet-fed comparison system](https://doi.org/10.1002/open.201900012)

## Prepared transfer and luminescence

`AntennaPhotophysics` combines rates in s⁻¹, coupling-derived
`TransferChannel` objects, and wavelength-resolved `EmissionLine` objects.
The same network can include ligand fluorescence, ISC, forward and reverse
energy transfer, metal relaxation, quenching and metal emission. Supply
the initial population per absorbed photon and the time points in seconds.
The output records first-hit probabilities, state occupations, single-visit
lifetimes, band yields, and photon flux and power for each resolved line
per initial excitation. First hits count one visit per excitation, while
the event counts include repeat visits.

### Electronic inputs

`diagonalize_soc` diagonalizes a supplied Hermitian SOC matrix and spin
component energies in eV. It returns energies and basis-character weights.
Use `transform_coupling` with the physical donor and acceptor bases to
evaluate $U_A^\dagger V U_D$ before taking squared magnitudes.
`SOCStateInteraction.transform_cartesian` puts supplied electric and
magnetic dipole operators in the same mixed-state frame. Assign each state
using its electronic character and give explicit populations to degenerate
or unresolved states. [State interaction](https://doi.org/10.1016/S0009-2614(02)00498-0)

For a common-orbital PySCF CASCI or CASSCF calculation,
`pyscf_esd.antenna_pyscf.cas_one_electron_matrix_element` contracts a
supplied spin-independent AO operator with two CI roots and the closed core.
Its AO indices are last, so scalar and Cartesian operator stacks use the same
call. `cas_spin_one_electron_matrix_element` also accepts independent spin
sectors and supplied spin-dependent one-body operators. It can contract
their spin-flip blocks. The common active orbitals and determinant convention
must match both roots. Supply the one-body SOC integrals separately.
The workflow needs emitting and accepting multiplets, couplings and
transition operators from a qualified electronic calculation or measured
inputs. A converged UKS checkpoint supplies a starting orbital basis.
[PySCF transition density](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#trans_rdm1)

### Transfer and emission conventions

- `TransferChannel` takes a complex electronic coupling in eV and an
  independent FC-weighted density in eV⁻¹. The rate is $2\pi |V|^2 F/\hbar$.
  The signed gap is donor minus acceptor. The density must correspond to
  that direction, thermal preparation and gap. Reverse transfer has its
  own channel. Combine coherent contributions at the amplitude level.
  Sum rates over distinct accepting states and average over initial states
  with explicit normalized weights.
- `sampled_spectral_overlap` normalizes a donor emission profile and
  acceptor absorption profile on their energy axes in eV before integrating
  their product. Convert wavelength-resolved densities with the appropriate
  Jacobian before use. `harmonic_fcwd` computes the density directly from
  donor and acceptor frequencies, Duschinsky rotation and displacement,
  a specified broadening kernel and vibrational preparation. It reports
  the zero-point correction and rejects an unresolved numerical density.
- `EmissionLine` accepts a known partial radiative rate or electric and
  magnetic line strengths in $(e a_0)^2$ and $\mu_B^2$. The vacuum Einstein
  coefficients are reported separately. Supply medium correction factors
  explicitly for each operator. For a single Stark-to-Stark line use the
  default degeneracy of one. Set `upper_degeneracy` when supplying
  strengths summed over equally populated unresolved upper sublevels.
  Integrated radiative bands can contribute to kinetics even when their
  individual lines are unresolved.

[Golden-rule transfer](https://doi.org/10.1016/j.jlumin.2013.01.008) · [Normalized spectral overlap and Eu transfer model](https://doi.org/10.1021/acs.jpca.2c03965) · [Einstein coefficients and strengths](https://www.nist.gov/pml/atomic-spectroscopy-compendium-basic-ideas-notation-data-and-formulas/atomic-spectroscopy)

### Command-line replay

`pyscf-esd antenna model.json --output results.antenna --verbosity 2` shows
timed stages and available channel details on stderr. Stdout gives the path
to `antenna.json`. The directory contains the text and offline HTML
reports. This small analytic example uses arbitrary rates to illustrate
the input format. [Verbosity controls](command-line.md#progress-verbosity)

```json
{
  "schema_version": 1,
  "states": {"ligand": 2.1, "metal": 2.0, "ground": 0.0},
  "initial": {"ligand": 1.0},
  "times_s": [0, 0.001, 0.01, 0.1],
  "rates": [{"source": "metal", "target": "ground", "rate_s": 300, "kind": "quenching"}],
  "transfers": [{"donor": "ligand", "acceptor": "metal", "coupling_ev": [0, 1e-7], "fcwd_ev_inverse": 1.5}],
  "emission_lines": [{"source": "metal", "target": "ground", "magnetic_strength_mu_b_squared": 1, "photon_band": "metal"}],
  "first_hit": {"metal": ["metal"]}
}
```

All state energies use a common reference in eV. A state energy can be
`null` when supplied rates or separate line energies make it unnecessary.
When both levels are specified, the command derives a missing line
wavenumber from their energies. A line terminating outside the network
uses `target: null` and an explicit `photon_wavenumber_cm_inverse`.
For Cartesian moments use `electric_moment_ea0` or `magnetic_moment_mu_b`
with three components. A complex component is `[real, imaginary]`.
For an integrated Gaussian profile supply `spectrum` with an increasing
`wavenumbers_cm_inverse` grid and a positive `sigma_cm_inverse`.
The profile integrates to the line photon yield over a sufficiently wide
grid. A finite `horizon_s` limits the window for event counts and yields.

Instead of `fcwd_ev_inverse`, a transfer can contain `sampled_overlap`
with `donor_energy_ev`, `donor_emission`, `acceptor_energy_ev` and
`acceptor_absorption`. A `harmonic` entry accepts
`donor_frequencies_hartree`, `acceptor_frequencies_hartree`, `rotation`,
`shift_au` and the harmonic solver controls. Its `broadening` object
specifies `kind` (`gaussian` or `lorentzian`) and `width_cm_inverse`
(standard deviation or half width at half maximum, respectively).
The `preparation` object can select thermal populations or vibrational
levels through `HarmonicPreparation`.

### Reading the outputs

- `report.html` is the visual report. It opens locally, with an overview,
  tables, figures, file links and a contextual bibliography.
- `report.txt` opens with the sample and key results. It groups the
  available energy gaps, state lifetimes, rates, line yields, losses, and
  measured-input estimates under labeled sections, with units and
  excitation bases at the point of use. Section citations refer to the
  DOI bibliography. The optional input `conditions` dictionary carries
  the sample, method, solvent, or excitation conditions as text or finite
  numeric values.
- `antenna.json` keeps the full numerical results and diagnostics.
  The CSVs provide editable views of transition rates and origins, state
  lifetimes, populations and photon fluxes over time, ED/MD contributions,
  and any supplied spectrum, excitation scan or experiment. CSV numbers
  are unrounded. `NA` covers unavailable and undefined entries, and zero
  is a numerical value. See the JSON for the unbounded-count flag and
  which data were available.
- Install the optional plots dependency from the source tree with
  `python -m pip install '.[plots]'`. The command renders the available
  populations, photon flux, emission and excitation brightness as PNG
  and editable SVG when Matplotlib is available. `--plots` requires
  plotting for plottable data. `--no-plots` writes just the data and report.
  The time plots preserve zero and label the scale. The emission figure
  gives integrated line counts and, when supplied, the broadened density
  in separate panels with their own units. It uses the supplied axis
  and Gaussian width without shifts or peak normalization.
- Papers relevant to the calculations are included automatically. Supply
  an optional `references` array for the sources of the input data.
  Each paper has an `id`, `title`, and `url` (a DOI or HTTPS URL).
  The optional `citation` is an abbreviated citation. Use `sections`
  to attach it to `data`, `energy_alignment`, `kinetics`, `transfer`,
  `emission`, `brightness`, or `experiment`. The bibliography
  distinguishes input data from method context. The report exports the
  bibliography in HTML, plain text, CSV and JSON.

An integrated band rate can generate an emission time trace. An
energy-resolved spectrum requires line energies and partial rates or
strengths. A model with lifetime and yield inputs alone gives the
experimental estimates as a table and summary.

### Energy alignment and the Latva criterion

Supply an `energy_alignment` block to compare a ligand triplet origin
with one or more metal levels. Use energies in cm⁻¹ on a stated ground
reference. The report gives the signed gap $E(T_1)-E(\mathrm{Ln}^*)$
and its value in eV for every supplied level.

Latva and coauthors studied aqueous Eu(III) and Tb(III) chelates. For
Tb(III) $^{5}D_4$, a gap below roughly 1,850 cm⁻¹ was associated with
back transfer and lower luminescence yield. The report flags that
specific case. State assignment, electronic coupling, vibronic overlap
and competing decay rates enter the quantitative kinetic model. The
Eu hfa–TPPO replay uses the experimentally assigned $^{5}D_2$ entry
and the subsequent cascade. [Latva et al.](https://doi.org/10.1016/S0022-2313(97)00113-0) ·
[Miyazaki et al.](https://doi.org/10.1021/acs.jpclett.4c02417)

The block can be run on its own. Tubau et al. use a Tb emitter at
20,400 cm⁻¹ and the ligand triplet inferred from the Gd analogue
at 77 K, 21,229 cm⁻¹. Their inputs give a gap of about 830 cm⁻¹.
[Tubau et al.](https://doi.org/10.1039/D4TC00902A)

```json
{
  "schema_version": 1,
  "conditions": {"sample": "3-Tb with 7-Gd phosphorescence reference"},
  "energy_alignment": {
    "ion": "Tb(III)",
    "ligand_triplet_label": "btfa T1",
    "ligand_triplet_cm_inverse": 21229,
    "metal_levels_cm_inverse": {"5D4": 20400},
    "energy_reference": "Excitation origins. Ligand triplet from the 7-Gd zero-phonon band at 77 K.",
    "reference_ids": ["tubau2024"]
  },
  "references": [{
    "id": "tubau2024",
    "title": "Slow magnetic relaxation and luminescence properties in β-diketonate lanthanide(III) complexes",
    "citation": "Tubau et al. · J. Mater. Chem. C 12, 8127–8144 (2024)",
    "url": "10.1039/D4TC00902A",
    "sections": ["energy_alignment", "data"]
  }]
}
```

## Quantify the antenna effect

Add a `quantification` block to a prepared kinetic model. Declare
`ligand_states` and `metal_states` as disjoint groups of excited states.
All radiative events from the declared metal states contribute to the
reported metal yield. `donor_states` selects ligand states for separate
capture calculations. `intrinsic_initial` contains a normalized
preparation for a direct excitation of the metal.

```json
{
  "ligand_states": ["ligand"],
  "metal_states": ["metal"],
  "donor_states": ["ligand"],
  "intrinsic_initial": {"metal": 1.0}
}
```

The report gives forward and back rates and event counts for each direct
ligand–metal pair. Its first-entry distribution assigns each excitation to
the first metal state reached. Later visits contribute to event counts.
At infinite time the yield after ligand excitation is the probability of
first reaching the metal times the yield conditional on that first entry.
The conditional yield uses the actual distribution of metal entry states.
The ratio of the ligand-excited yield to the chosen direct-metal yield
depends on both preparations and may exceed one. A finite `horizon_s`
applies to the reported counts, yields and first-entry probabilities.
The product decomposition is reported for the infinite horizon.

The terminal budget accounts for initially terminal population, exits
with photons, exits through each dark process, and remaining population.
A modeled state with zero outgoing events is terminal. An intermediate
quenching, ISC, or relaxation event appears in its own event count.

To evaluate the excitation action spectrum, put `excitation_scan` inside
`quantification`. Supply `wavelength_nm` on a positive increasing grid
and `molar_absorptivity_l_mol_inverse_cm_inverse` as a mapping from
excited-state labels to absolute molar absorptivity curves on that grid.
The command computes the absorbed-state fractions, the yield per absorbed
photon and the brightness $B(\lambda)=\sum_i \varepsilon_i(\lambda)\Phi_i$, with contributions
from ligand and direct metal excitation. Use compatible chemical and
optical conditions for the absorption and quantum yields. Absolute
detector counts also need the incident photon number, optical path
and collection efficiency. [A measured Eu brightness example](https://doi.org/10.1002/ejic.202300785)

### Estimate rates from measured data

The same command accepts a JSON file with `schema_version` and an
`experiment` block. It can run these calculations with or without an
electronic or kinetic model. The example below uses the published
Eu/Gd hfa–TPPO lifetimes and Eu yield in THF.

```json
{
  "schema_version": 1,
  "experiment": {
    "donor_transfer": {
      "paired_lifetime_s": 6.54e-11,
      "reference_lifetime_s": 1.2e-6,
      "paired_sigma_s": 2e-13,
      "reference_sigma_s": 1e-8
    },
    "metal_decay": {"lifetime_s": 8e-4, "intrinsic_quantum_yield": 0.64},
    "sensitization": {
      "ligand_excited_metal_quantum_yield": 0.48,
      "directly_excited_metal_quantum_yield": 0.64
    }
  }
}
```

`donor_transfer` computes the difference of inverse lifetimes and
the conditional transfer efficiency under the matched-background-loss
assumption. A nonpositive difference is reported as unresolved. The
reference donor must represent the same state and conditions.
`metal_decay` obtains the radiative and nonradiative rates for one
emitting level with parallel first-order decay, using the intrinsic
quantum yield or `radiative_lifetime_s`.
`sensitization` reports the apparent ratio of the indirect to intrinsic
yield. The 0.64 in this example is the published Eu intrinsic yield
derived with the magnetic-dipole reference. Optional input sigmas and
correlations propagate first-order measurement uncertainties.
`brightness` takes `wavelength_nm`,
`molar_absorptivity_l_mol_inverse_cm_inverse`, and `metal_quantum_yield`
measured at that wavelength. [Miyazaki et al.](https://doi.org/10.1021/acs.jpclett.4c02417) ·
[Radiative lifetime from a corrected Eu spectrum](https://doi.org/10.1039/B107770H)

## Eu/Gd hfa–TPPO trace validation

The worked example uses 315 nm time-resolved PL in Ar-bubbled THF.
It reads measured curves digitized from the authors' SI, with timing and
extraction details in `examples/antenna_eu_gd_data/README.md`. The
measured Eu 490 and 585 nm decay windows calibrate the metal relaxation
rates. A separate 0.80 ms lifetime constrains the emitting level.
The 615 nm trace is reserved from the rate calibration. One multiplicative
gain uses alternating samples, and the remaining samples measure the
relative shape error. The benchmark takes the first Eu and ligand-triplet
lifetimes from the article's transient absorption assignment.

```console
python -m pip install '.[anharmonic]'
python examples/validate_antenna_eu_gd.py --output antenna-validation.json
```

At a normalized RMSE threshold of 0.10, the 585 nm trace and the held-out
615 nm shape pass overall. The 615 nm rise passes separately and its late
tail misses the threshold. The 490 nm trace misses overall and its
resolved decay after 1 ns passes. The prompt 400 nm signal is an
instrument-response diagnostic. The Gd trace uses a fixed slow
triplet component and a fast empirical component fitted on alternating
samples. These comparisons constrain a kinetic and observation model.
The yield example uses a measured yield-derived branching fraction.
The source notes document the inconsistent singlet and triplet rate
labels and the conflicting quantum-yield excitation wavelengths.
[Article](https://doi.org/10.1021/acs.jpclett.4c02417) ·
[Supporting information](https://doi.org/10.1021/acs.jpclett.4c02417.s001)
