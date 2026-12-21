# API reference

The public namespace is `pyscf_esd`. With PySCF installed, `from pyscf import esd` exposes the same objects and adds convenience functions for molecular electronic calculations. Use the [Python API guide](api.md) for complete examples and [prepared-data contracts](prepared-data.md) when supplying your own surfaces or overlaps.

Signatures below show the user-facing parameters. `ArrayLike` accepts NumPy arrays and compatible numeric sequences. Shapes are given in atom order, Cartesian order `x, y, z`, and signed normal-mode order. Values must be finite. Function docstrings remain available through `help(function)` in the installed version.

## Molecular workflow

### `pyscf.esd.run`

```text
esd.run(mol, *, xc="pbe0", target_index=0, **options)
```

`mol` is a built `pyscf.gto.Mole` with `spin=0`, a single named basis string, spherical all-electron orbitals, point nuclei, real atoms and `symmetry=False`. The function transfers its geometry, charge, basis and ordered isotope masses into the workflow. `target_index` is zero-based and identifies the singlet at the relaxed ground-state geometry. Other options are passed to `run_vibronic`. The root request includes at least one state above the target where the excitation space allows it.

Use `run_vibronic` directly when you need to supply an explicit `Settings` object. [Namespace source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf/esd/__init__.py)

### Run vibronic

```text
run_vibronic(
    symbols, coordinates_bohr, settings=None, *,
    target_index=0, masses_amu=None, model="auto", backend="cpu",
    solvent=None, process="both", temperature_kelvin=0.0,
    coverage=0.995, max_quanta=32, max_overlaps=250_000,
    spectral_engine="sticks", sigma_cm_inverse=50.0,
    trace_relative_tolerance=1e-6, trace_step_cm_inverse=None,
    fallback_xc=(), harmonic_archive=None, optimizer="auto",
    optimization_checkpoint=None, resume_optimization=False,
    root_following="isolated", progress=None,
)
```

- `symbols` contains one element symbol per atom. `coordinates_bohr` has shape `(n_atoms, 3)` and requires at least two atoms.
- `settings=None` selects PBE0/def2-TZVPD. An explicit `Settings` object fixes the electronic recipe and tolerances.
- `masses_amu` optionally supplies a positive `(n_atoms,)` mass array for the same atom order. Otherwise the workflow uses the PySCF isotope-averaged masses.
- `model` selects `auto`, `ah` or `vg`. `backend` selects `cpu` or `gpu`. A named `solvent` requests equilibrium C-PCM and requires `backend="gpu"`.
- `process` selects `both`, `absorption` or `emission`. Each direction uses its own initial-surface populations at `temperature_kelvin`.
- `coverage` is the target for the numerical coverage checks. `max_quanta` bounds the adaptive total vibrational quantum cutoff. `max_overlaps` bounds the product of initial and final harmonic basis sizes.
- `fallback_xc` is an ordered sequence of allowed alternative functional names. Each attempted functional starts a complete electronic preparation with its own root ordering.
- `harmonic_archive` is an optional file path for the prepared harmonic model. A successful preparation writes it before automatic anharmonic screening or the spectral solve. It can be passed to `run_harmonic_archive`.
- `progress` accepts a callback receiving one stage message as a string. For example, `progress=print` displays updates. The [CLI verbosity levels](command-line.md#progress-verbosity) control the driver’s terminal output.

Returns `VibronicResult`. A checked calculation that cannot qualify the requested result raises `WorkflowIncomplete`. Invalid input can raise `ValueError`. [Workflow source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/workflow.py)

### `Settings`

Import with `from pyscf_esd.cpu import Settings` or `from pyscf import esd` followed by `esd.Settings`.

```text
Settings(
    basis, xc, nstates=5, charge=0, grid_level=4,
    scf_conv_tol=1e-11, scf_residual_tol=1e-7,
    td_residual_tol=1e-8, max_cycle=100,
    cphf_conv_tol=1e-10, cphf_max_cycle=100,
    direct_scf_tol=1e-13, stability_checks="minima",
)
```

`basis` is a PySCF basis name and `xc` uses PySCF/LibXC syntax. `nstates` requests response roots. `grid_level` is an integer from 0 through 9. `scf_conv_tol` controls the SCF energy convergence criterion. `scf_residual_tol`, `td_residual_tol` and `cphf_conv_tol` control the checked orbital, TDA and coupled-perturbed equations. `max_cycle` and `cphf_max_cycle` set their iteration budgets. `direct_scf_tol` controls direct integral screening. `stability_checks` accepts `minima` or `all`.

The supported electronic models depend on the selected derivative route. Consult [method selection](using-methods.md) before choosing an XC expression. A functional accepted by PySCF still needs the derivative orders and solvent response used by the requested ESD route. [Settings source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/cpu.py)

### `VibronicResult` and `WorkflowIncomplete`

`VibronicResult` provides `model_requested`, `model_used`, `spectra`, `diagnostics` and the computed `physical_properties` property. `spectra` maps process names to `HarmonicSpectrum` or `AnharmonicSpectrum`. Read `model_used` to determine which model the automatic calculation qualified.

`WorkflowIncomplete` provides `diagnostics`, `partial_spectra`, `partial_profiles` and `partial_moments`. The partial dictionaries can be empty when failure occurs during electronic preparation. Coverage and status in the diagnostics determine how to interpret retained data. [Output interpretation](numerical-results.md)

### `format_physical_report` and `write_physical_report`

`format_physical_report(result_or_properties, *, detailed=True)` returns a string. Use `detailed=False` for a compact summary. The detailed report can include electronic and vibrational diagnostics, assignment and convergence information, trace moments, or the sublevel contributions of prepared phosphorescence.

`write_physical_report(result_or_properties, path)` writes a UTF-8 `.txt` report or the numerical properties as `.json`. Both functions accept a result with `.physical_properties` or a saved properties dictionary and use its available fields. For CLI sticks, the driver adds Gaussian profile properties when broadening is enabled.

## Prepared intersystem crossing

```python
from dataclasses import replace

from pyscf_esd import ISCBroadening, ISCPreparation, load_isc_channel, run_prepared_isc

channel = load_isc_channel("S1-T1.npz")
preparation = ISCPreparation(temperature_kelvin=77)
width = ISCBroadening("gaussian", width_cm_inverse=250)
result = run_prepared_isc(channel, preparation=preparation, broadening=width)
print(result.converged, result.total_rate_s_inverse)

# Independent gap and linewidth sensitivity replays.
from pyscf_esd.spectral_properties import HARTREE_TO_WAVENUMBER

shifted = replace(channel, electronic_gap_hartree=channel.electronic_gap_hartree + 100 / HARTREE_TO_WAVENUMBER)
gap_probe = run_prepared_isc(shifted, preparation=preparation, broadening=width)
width_probe = run_prepared_isc(channel, preparation=preparation,
                              broadening=replace(width, width_cm_inverse=2 * width.width_cm_inverse))
```

`ISCChannel` accepts the two frequency vectors in Hartree, `electronic_gap_hartree` as the final-minus-initial electronic minimum difference, and `soc_hartree` in the declared spin basis. `rotation` and `shift_au` define `Q_f = rotation @ Q_i + shift_au`. Optional `soc_derivatives` have shape `(n_modes, n_spin)` in the signed modes at `expansion_origin="initial"` or `"final"`. The coordinates are in sqrt(electron mass)·bohr. Complex SOC values and slopes must share an electronic phase and spin basis. `save_isc_channel(path, channel)` writes these prepared data for exact nuclear replay. A normalized `spin_weights` array gives the initial sublevel populations for reverse ISC. Otherwise the total sums the resolved spin channels.

`prepare_isc_channel(initial_mol, final_mol, initial_hessian, final_hessian, *, initial_energy_hartree, final_energy_hartree, initial_gradient, final_gradient, soc_hartree, ...)` builds the signed map from two completed PySCF stationary surfaces. The Hessians and gradients follow the shapes and units below. Supply corresponding ordered atoms, consistent isotope masses and the same electronic energy reference across the two independently tracked surfaces. The function also accepts `soc_cartesian_derivatives_hartree_per_bohr` with shape `(n_atoms, 3, n_spin)` at the declared expansion geometry. The Cartesian coordinate axis uses that Mole's native frame. The declared SOC spin basis is retained through alignment.

`ISCPreparation(initial_quanta=((1, 0),))` selects one initial vibrational level for a two-mode model. To replay an incoherent mixture, supply one occupation vector per component and normalized `weights`. `ISCBroadening("gaussian", width_cm_inverse=w)` takes the Gaussian standard deviation. `ISCBroadening("lorentzian", width_cm_inverse=w)` takes the Lorentzian half width at half maximum. Both densities are normalized over signed mismatch in cm⁻¹.

`run_prepared_isc` defaults to the all-final-level correlation method. `time_step_inverse_cm` and `time_window_inverse_cm` specify coarse seeds. The solver halves the step, doubles the window and compares to an incommensurate grid at the same physical linewidth. The default `convergence_rtol` is 0.005 and `convergence_atol_s_inverse` can set a rate-scale floor for dark channels. Use `method="explicit"` with `initial_max_quanta`, `final_max_quanta` and `max_overlaps` for small reference models. The explicit solver qualifies the retained rate against a bound from omitted coupling strength and the kernel peak. `result.to_dict()` includes the convergence checks, signed gaps, accepting-state window, preparation, width, resolved rates and spin sums.

### Prepare triplet-to-ground-singlet ISC from PySCF TDA

`PySCFTDASOC.reverse_isc_soc(triplet_root=0, *, triplet_phase=1)` selects the ground bra and the three Cartesian spin components of a retained native triplet ket. `triplet_root` is a zero-based index in the original TDA solution, even if the SOC matrix retains those roots in a different order. The returned `GroundTripletSOC.soc_hartree` contains the signed complex matrix elements $\langle S_0|H_{\mathrm{SO}}|T_{i,x/y/z}\rangle$ in Hartree. `triplet_phase=-1` flips the ket phase.

`analytic_tda_ground_triplet_soc(triplet_tda, triplet_root=0, *, triplet_phase=1, ...)` computes the same bare Breit–Pauli SOMF matrix elements and their analytic gradients. `GroundTripletSOC.cartesian_derivatives_hartree_per_bohr` has shape `(n_atoms, 3, 3)` with nuclear Cartesian displacement on the second axis and the fixed `x, y, z` spin basis on the third. Both the SOC and its slopes use the same electronic phase. The derivatives include the integral, orbital, density and triplet-amplitude responses. This route requires a converged gas-phase all-electron CPU RKS reference with a global LDA/GGA functional, an unpruned primary grid and an isolated triplet root. Solve at least one higher triplet root when the spectrum is truncated.

```python
from pyscf_esd import analytic_tda_ground_triplet_soc, prepare_reverse_isc_channel, save_isc_channel

# triplet_tda is solved at the emitting minimum. The stationary T1 and S0
# surface data have total energies in Hartree and use a common reference.
soc = analytic_tda_ground_triplet_soc(triplet_tda, triplet_root=0)
reverse = prepare_reverse_isc_channel(
    triplet_tda.mol, ground_mol, triplet_hessian, ground_hessian,
    coupling=soc, spin_weights=(1/3, 1/3, 1/3),
    initial_energy_hartree=triplet_energy, final_energy_hartree=ground_energy,
    initial_gradient=triplet_gradient, final_gradient=ground_gradient,
)
save_isc_channel("T1-S0.npz", reverse)
```

`prepare_reverse_isc_channel` checks that the SOC was evaluated with the ordered atoms, geometry and Cartesian frame of `expansion_origin`. The default is `"initial"` for the triplet minimum. Use `"final"` if the expansion was evaluated at the ground-singlet minimum. Conventional state labels must name an excited triplet and `S0`. Descriptive labels can identify those same surfaces. With a constant `GroundTripletSOC` from the retained matrix, the adapter can also take externally qualified `soc_cartesian_derivatives_hartree_per_bohr` in the same phases and frame.

`spin_weights` are nonnegative populations that sum to one in the declared spin basis. They enter the total as an incoherent average over the initial triplet sublevels. For a singlet initial state, the total sums the three accepting triplet components. `ISCPreparation` controls the initial vibrational populations independently of the spin weights. When `spin_preparation` is explicit, every conventional state label must agree with its spin direction. `save_isc_channel` writes version 2 for this explicit preparation and version 1 otherwise. `load_isc_channel` supports both versions. [Command-line replay](command-line.md#prepared-intersystem-crossing-rates)

## Prepared internal conversion

```python
from pyscf_esd import ICBroadening, ICChannel, ICPreparation, run_prepared_ic, save_ic_channel

# One-mode test model with the accepting one-quantum line at resonance.
channel = ICChannel(
    [0.01], [0.01], electronic_gap_hartree=-0.01, derivative_couplings_au=[1e-5],
)
result = run_prepared_ic(
    channel, preparation=ICPreparation(initial_quanta=[0]),
    broadening=ICBroadening("gaussian", width_cm_inverse=100),
)
print(result.converged, result.rate_s_inverse)
save_ic_channel("S1-S0.npz", channel)
```

`ICChannel` uses two same-spin surfaces, labelled `S1` and `S0` by default. In each signed vibrational basis the frequencies are in Hartree and the mass-weighted coordinates are in $\sqrt{m_e}\,a_0$. `rotation` and `shift_au` give the orthogonal Duschinsky map `Q_f = rotation @ Q_i + shift_au`. Enter the final-minus-initial **electronic** minimum gap in Hartree. The solver adds the signed zero-point correction once.

`derivative_couplings_au[j]` is the signed coupling $d_j=\langle\mathrm{el}_f|\partial/\partial Q_{i,j}|\mathrm{el}_i\rangle$ at the initial minimum, expressed in the same initial normal-mode basis in $1/(\sqrt{m_e}\,a_0)$. `prepare_ic_channel` takes stationary geometries, gradients and Hessians in the same units and shapes as `adiabatic_hessian` below. It also accepts `cartesian_derivative_couplings_per_bohr` with shape `(n_atoms, 3)` in the native frame of the initial geometry. Use matched atoms and isotope masses, a common electronic energy reference and a tracked electronic state pair. The adapter projects supplied Cartesian couplings onto the initial modes.

### Prepare an excited-state pair from PySCF TDA

`analytic_tda_pair_derivative_coupling(td, final_root, initial_root, *, final_phase=1, initial_phase=1, ...)` uses one solved spin manifold at the kinetic initial geometry. Supply singlet TDA for an $S_n\to S_m$ pair or triplet TDA for a $T_n\to T_m$ pair in one common spin component. Both zero-based indices select excited roots. `TDAPairDerivativeCoupling.cartesian_per_bohr` contains $\langle\mathrm{el}_f|\nabla_R|\mathrm{el}_i\rangle$ in bohr⁻¹ with shape `(n_atoms, 3)`. The result reports `vertical_gap_hartree` in the derivative denominator convention (initial minus final at this geometry), root separations and response diagnostics. The prepared adiabatic gap uses the final-minus-initial energy difference of the two stationary minima.

Each phase argument multiplies its native real TDA root by `+1` or `-1`. Swapping the roots at the same geometry with the same physical phases reverses the sign of the coupling. The routine differentiates the spin-adapted singles with the moving orbital connection in the native Cartesian frame and uses no electron-translation-factor correction. It requires a converged gas-phase all-electron CPU RKS reference, a global LDA/GGA functional, the unpruned primary grid and isolated roots. Solve at least one higher root when the spectrum is truncated. Both conventional and supported full-metric density-fitted CPU references are available through the analytic response.

```python
from pyscf_esd import analytic_tda_pair_derivative_coupling, prepare_tda_ic_channel, save_ic_channel

# td is solved at the initial minimum and includes the first three roots.
nac = analytic_tda_pair_derivative_coupling(td, final_root=0, initial_root=1)
pair = prepare_tda_ic_channel(
    td.mol, final_mol, initial_hessian, final_hessian,
    coupling=nac,
    initial_energy_hartree=initial_energy, final_energy_hartree=final_energy,
    initial_gradient=initial_gradient, final_gradient=final_gradient,
)
save_ic_channel("excited-pair.npz", pair)
```

The adapter checks the NAC's ordered atoms, geometry and frame against the supplied initial molecule and projects the vector onto the signed initial normal modes. Custom labels can describe the tracked states or renumber the spectroscopic ranks. Conventional labels must identify distinct excited states in the NAC's spin manifold. The Hessians and gradients use the [stationary-surface units](#adiabatic_hessian). The archived channel can be replayed with `load_ic_channel` and `run_prepared_ic`.

### Ground–excited GPU coupling and IC replay

For gas-phase singlet TDA on GPU, call `point.cartesian_derivative_coupling(root_index, phase=phase)` on the converged `pyscf_esd.gpu.solve_point` result at the initial excited-state geometry. Pass the returned array as `cartesian_derivative_couplings_per_bohr` and use `point.mol` as the initial molecule. The zero-based root and the phase sign must match the tracked state at that geometry. Request at least one higher root unless the full TDA space is solved. The method checks separation from S0 and neighboring roots and uses the vertical excitation energy at that geometry for the native derivative coupling.

The GPU adapter supports closed-shell all-electron LDA/GGA references, including hybrids. It uses the experimental GPU4PySCF 1.9.2 direct or density-fitted NAC interface with fixed XC quadrature and the standard Z-vector. Increase `Settings.grid_level` to check residual quadrature effects and use `Settings.cphf_conv_tol` and `Settings.cphf_max_cycle` to control the response solve. The adapter checks the preconditioned response residual against the requested tolerance or $\sqrt{\epsilon_{64}}$, whichever is larger, to account for the native FP64 Krylov cutoff. Set `electron_translation=True` to apply the native electron-translation-factor correction. This replaces the asymmetric AO overlap term to restore translational invariance in the continuous-grid limit and can change the coupling projected onto vibrational modes. Record the convention used when comparing rates. [GPU4PySCF NAC source](https://github.com/pyscf/gpu4pyscf/blob/v1.9.2/gpu4pyscf/nac/tdrks.py)

The weak-coupling model uses the constant first-order nuclear operator $-\sum_j d_j\,\partial/\partial Q_{i,j}$. It sums the signed mode amplitudes coherently for each initial–final vibrational pair. `ICPreparation` accepts a Boltzmann temperature (default 0 K), one occupation vector, or multiple vectors with normalized population `weights`. `ICBroadening` takes a Gaussian standard deviation or Lorentzian half width at half maximum in cm⁻¹. The supplied width is the resonance kernel for the rate.

`run_prepared_ic` uses all final vibrational levels by default and validates the time integration. Use `method="explicit"` with occupation and overlap limits to check small models. The result includes the scalar rate in s⁻¹, numerical convergence status, integrated coupling strength in Hartree² and an error estimate for the selected kernel. The model assumes harmonic wells and a geometry-independent derivative coupling and omits higher-order derivative terms. It requires an electronic NAC and a weakly coupled state pair away from a conical intersection.

For an unconverged downhill Gaussian correlation calculation at 0 K or with a selected incoherent mixture, the solver can repeat the integration with an exponential tilt of the vibrational transition strengths. The Gaussian argument shifts analytically, preserving the same broadened rate while reducing cancellation. The retry requires a uniformly stable tilted final-mode covariance, bounds sampling aliases and truncation from the positive spectral measure, and checks the result against the original numerical error interval. A successful retry records the tilt, the original estimate, and the additional alias and roundoff diagnostics. If the retry fails these checks or cannot meet the supplied time-grid budget and convergence tolerances, the original numerical status and estimate are retained.

`load_ic_channel(path)` replays numeric inputs written with `save_ic_channel(path, channel)`. [Command-line replay](command-line.md#prepared-internal-conversion-rates)

### Check coupling slopes from retained samples

`phase_matched_coupling_slopes(coarse_samples, fine_samples, *, coarse_step, coarse_state_overlaps, fine_state_overlaps, minimum_overlap=0.9, atol=1e-8, rtol=0.01)` accepts samples already tracked at `(-h, +h)` and `(-h/2, +h/2)` per direction. Each coupling array has shape `(n_directions, 2, ...)`. Each overlap array has shape `(n_directions, 2, 2)` and holds the signed overlap of the displaced final and initial real states with their respective reference states, in that order. Use the same geometry frame and, for SOC, the same fixed spin basis throughout. The function aligns the signs and checks the difference between the two centered estimates. `CouplingSlopes.derivatives` contains the fine-step estimate and `step_halving_change` records the componentwise change. Units follow the supplied coupling and displacement units.

Qualified Cartesian SOC slopes can enter `prepare_reverse_isc_channel`. NAC slopes characterize the local variation, while `run_prepared_ic` uses the constant NAC at the initial minimum. Asymmetric-water tests compared the pair NACs with spin-adapted determinant overlaps and the bare SOC slopes with phased displaced SOMF matrices at 0.001 and 0.0005 bohr. The largest directional differences across both steps were $1.31\times10^{-7}$ bohr⁻¹ for the singlet pair, $4.23\times10^{-8}$ bohr⁻¹ for the triplet pair and $2.68\times10^{-11}$ Hartree/bohr for the SOC slope. The tests also exercised weak-coupling rates and archive replay.

## Prepared harmonic models

### `adiabatic_hessian`

Import from `pyscf_esd.pyscf_adapter` or `pyscf.esd`.

```text
adiabatic_hessian(
    ground_mol, excited_mol, ground_hessian, excited_hessian, *,
    ground_energy_hartree, excited_energy_hartree,
    ground_gradient, excited_gradient, masses_amu=None,
    stationary_tolerance=1e-5, subspace_tolerance=1e-3,
)
```

The two endpoint geometries have matching ordered atoms and charge. Each Hessian has PySCF shape `(n_atoms, n_atoms, 3, 3)` and units Hartree/bohr². Each gradient has shape `(n_atoms, 3)` and units Hartree/bohr. Each electronic total energy is evaluated on its own surface at its own geometry.

The stationarity limit applies to the largest per-atom gradient norm. `subspace_tolerance` bounds the departure of each vibrational overlap singular value from one before the overlap is fitted to an orthogonal Duschinsky matrix. The default is `1e-3`. Both surfaces use the same ordered masses.

Returns `AdiabaticHessianParameters` with the two frequency arrays, `gap_00_hartree`, `rotation`, `shift_au`, signed Cartesian normal-mode derivatives, alignment transformations and subspace diagnostics. Its `.spectrum(...)` method accepts a real dipole expanded in the ground-state frame and handles the inverse coordinate map for emission. [Adapter source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/pyscf_adapter.py)

### `run_prepared_ah`

```text
run_prepared_ah(
    parameters, transition_dipole_au, *, electronic_method,
    dipole_derivatives_au=None, emission_transition_dipole_au=None,
    emission_dipole_derivatives_au=None, process="both",
    temperature_kelvin=0.0, coverage=0.995,
    max_quanta=32, max_overlaps=250_000, progress=None,
)
```

`parameters` is an `AdiabaticHessianParameters` object. `electronic_method` is a nonempty description of the method that produced both surfaces. The dipole has shape `(3,)` in e·bohr and refers to the ground minimum. Optional derivatives have shape `(n_modes, 3)` with respect to its signed ground normal coordinates. The resulting `VibronicResult` identifies electronic validation as `caller_supplied` and runs the ordinary adaptive nuclear coverage checks. [Prepared AH example](prepared-data.md#reuse-two-completed-minima)

Supply `emission_transition_dipole_au` to use an independent expansion at the excited origin. Optional `emission_dipole_derivatives_au` refer to the signed excited normal coordinates. Both dipoles and the derivative vector components use the common Cartesian frame. Without an independent expansion, emission uses the ground expansion evaluated in the excited coordinates.

### Harmonic archive

```text
save_harmonic_model(
    path, parameters, transition_dipole_au, *, electronic_method,
    dipole_derivatives_au=None, emission_transition_dipole_au=None,
    emission_dipole_derivatives_au=None, metadata=None,
)
load_harmonic_model(path)
run_harmonic_archive(path, **nuclear_options)
```

The writer uses the same AH parameters and dipole inputs as `run_prepared_ah`. The parent directory must exist. The file is replaced atomically after a successful write. Optional source metadata is a JSON-compatible mapping. The loader validates the version and its numeric arrays with pickling disabled and returns `PreparedHarmonicModel`. Use its `.parameters`, `.metadata` and dipole attributes for inspection. Call `.run(...)` or `run_harmonic_archive(...)` with `process`, `temperature_kelvin`, `coverage`, `max_quanta`, `max_overlaps` or `progress` to use the same adaptive harmonic solver. [Archive examples and conventions](prepared-data.md#save-and-replay-a-harmonic-model)

### `vertical_gradient`

```text
vertical_gradient(
    mol, ground_hessian, excited_gradient, *,
    vertical_excitation_hartree, transition_dipole_au, masses_amu=None,
)
```

Import from `pyscf_esd.pyscf_adapter`. Supply the ground-state Hessian and total excited-state gradient at the same stationary ground geometry. The adapter returns `VerticalGradientParameters` with equal surface frequencies, signed displacement, modeled 0–0 gap, reorganization energy and signed Cartesian normal-mode derivatives. This adapter consumes completed electronic data.

## Harmonic spectral solvers

### `harmonic_spectrum`

```text
harmonic_spectrum(
    initial_frequencies_hartree, final_frequencies_hartree, *,
    gap_00_hartree, transition_dipole_au,
    initial_max_quanta, final_max_quanta,
    rotation=None, shift_au=None, dipole_derivatives_au=None,
    temperature_kelvin=0.0, process="absorption", max_overlaps=250_000,
)
```

Each frequency vector contains positive vibrational energy quanta ℏω in Hartree. `gap_00_hartree` is the signed final-minus-initial energy including zero-point energies. The coordinate relation is `Q_final = rotation @ Q_initial + shift_au`. `rotation=None` gives the identity and `shift_au=None` gives zero displacement. The dipole and optional `(n_modes, 3)` derivatives refer to `Q_initial=0`. This low-level solver also supports complex dipole amplitudes.

The two integer cutoffs bound total quanta across all modes on each surface. The returned `HarmonicSpectrum` gives positive-photon-energy sticks. At finite temperature, omitted initial populations retain their missing weight in the coverage accounting. [Harmonic source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/harmonic.py)

### `HarmonicSpectrum`

- `photon_energy_hartree` is a one-dimensional array with one positive photon energy per line.
- `initial_quanta` and `final_quanta` have shape `(n_lines, n_modes)` and describe the corresponding harmonic basis states.
- `population` gives the initial-state thermal population for each line. Multiple final transitions from the same initial state share that population.
- `dipole_strength_au2` gives the squared Cartesian transition dipole norm. `thermal_strength_au2` multiplies it by `population`.
- `transition_dipole_au`, when supplied by the solver, has shape `(n_lines, 3)` and retains the Cartesian amplitudes. `condon_transition_dipole_au` gives the constant-dipole contribution in the chosen expansion.
- `initial_population_coverage` reports retained initial weight. `final_dipole_strength_coverage` reports dipole closure and can be `None` for an exactly dark model.
- `positive_photon_moments` holds retained moments and bounds used to qualify photon-weighted quantities, including absorption strength and emission rate.

### `thermal_harmonic_spectrum`

```text
thermal_harmonic_spectrum(
    initial_frequencies_hartree, final_frequencies_hartree, *,
    gap_00_hartree, transition_dipole_au,
    dipole_derivatives_au=None, rotation=None, shift_au=None,
    process, temperature_kelvin, fwhm_cm_inverse,
    step_cm_inverse=None, tail_tolerance=1e-12,
    max_grid_points=2**20, include_dipole_strength_density=False,
)
```

Uses the same harmonic coordinate and phase conventions. It returns a `ThermalSeparableSpectrum` evaluated through the all-quanta thermal characteristic function. `fwhm_cm_inverse` is the full Gaussian width. `step_cm_inverse` controls the spectral mesh independently. `include_dipole_strength_density=True` retains the reduced dipole-strength profile as an additional array. Photon-weighted profiles retain the E or E³ factor for absorption or emission. [Thermal source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/thermal_separable.py)

### `harmonic_trace_moments`

This opt-in prototype computes moments of orders 0 through 4 from a harmonic Franck–Condon or linear Herzberg–Teller model, including at finite temperature. Supply initial and final frequencies in Hartree and the signed final-minus-initial 0–0 gap in Hartree (usually negative for emission). The coordinate convention is `Q_final = rotation @ Q_initial + shift_au`, with dipole derivatives in the initial coordinates.

```python
from pyscf_esd import harmonic_trace_moments

result = harmonic_trace_moments(
    [0.005], [0.005], gap_00_hartree=0.10,
    transition_dipole_au=[1.0, 0.0, 0.0], temperature_kelvin=298.15,
)
first = result.moments[1]
print(first.positive_photon_moment, first.positive_photon_error_estimate)
```

`all_line_moment` sums signed photon energies raised to the requested order, weighted by thermal population and squared transition dipole. Its units are squared atomic dipole units times Hartree to that order. Each order also reports a numerical error estimate and an upper bound on the contribution from nonpositive photon energies. The bound uses numerically evaluated traces. `positive_photon_moment` is available when the estimated error meets `relative_tolerance`, and is `None` otherwise. Qualified orders give population-weighted oscillator strength for absorption (order 1), or the vacuum Einstein A rate and radiant power for emission (orders 3 and 4).

## Sampled anharmonic surfaces

### `solve_dvr`

```text
solve_dvr(
    grid, potential_hartree, *, boundary, n_levels,
    kinetic_coefficient=1.0, period=None,
)
```

Solves `H = -kinetic_coefficient / 2 * d²/dq² + V(q)` on a strictly increasing uniform grid. `boundary` selects `dirichlet`, `periodic` or `antiperiodic`. A mass-weighted coordinate uses `kinetic_coefficient=1`. A rotor angle in radians uses `1 / inertia`, with inertia in electron-mass·bohr². Rotor samples omit the duplicate endpoint and default to a period of `2*pi`. The current grid-size limit is 1,024 points.

`DVRResult` contains `grid`, `spacing`, `domain`, `boundary`, `kinetic_coefficient`, all finite-grid eigenvalues and retained eigenvectors. `coefficients[:, level]` is Euclidean-normalized. `wavefunctions` divides those coefficients by `sqrt(spacing)`. Grid-operator matrix elements use the coefficients directly. [DVR source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic_dvr.py)

### `HarmonicSpectators`

```text
HarmonicSpectators(
    initial_frequencies_hartree, final_frequencies_hartree,
    initial_max_quanta, final_max_quanta,
    rotation=None, shift_au=None,
)
```

Defines modes separable from an active DVR coordinate, with the same harmonic affine convention as above. Exclude the active coordinate. The cutoffs apply to explicit sticks. The thermal characteristic-function solver sums all harmonic spectator states and uses the frequency and coordinate data independently of those cutoffs.

### `anharmonic_spectrum`

```text
anharmonic_spectrum(
    initial, final, *, transition_dipole_au,
    temperature_kelvin=0.0, process="absorption",
    spectators=None, max_transitions=250_000,
)
```

`initial` and `final` are `DVRResult` objects on the same grid and common electronic energy reference. The dipole is a real `(3,)` vector or `(n_grid, 3)` samples. If either nuclear boundary is antiperiodic, pass a `PhasedRotorDipole` with the product of the two nuclear closure signs. `max_transitions` bounds active-times-spectator pairs before photon filtering.

The returned `AnharmonicSpectrum` has the common energy, population, strength and coverage arrays. Its assignments use `initial_level`, `final_level`, `initial_spectator_quanta` and `final_spectator_quanta`. DVR level labels are zero-based. Retained level cutoffs must preserve complete degenerate manifolds. [Anharmonic source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic.py)

### `thermal_separable_spectrum`

```text
thermal_separable_spectrum(
    initial, final, *, transition_dipole_au,
    process, temperature_kelvin, fwhm_cm_inverse,
    spectators=None, step_cm_inverse=None,
    tail_tolerance=1e-12, max_grid_points=2**20,
)
```

Uses the same active DVR contract and all-quanta harmonic spectators. The active partition function includes all finite-grid eigenvalues, so retained coefficients can expose a population tail. Increase retained levels and refine the electronic scan independently of the output spectral mesh.

### `ThermalSeparableSpectrum`

The two main output arrays are `wavenumber_cm_inverse` and `photon_weighted_density_per_cm_inverse`. Their entries use the same spectral grid. The ordinate contains dipole strength multiplied by photon energy in Hartree for absorption or its cube for emission, per cm⁻¹.

Metadata include `process`, `temperature_kelvin`, `fwhm_cm_inverse`, `step_cm_inverse`, `origin_00_cm_inverse`, `centroid_cm_inverse`, both coverage measures, `signed_dipole_strength_au2`, `positive_photon_weighted_strength`, `tail_probability_bound`, `auxiliary_sigma_cm_inverse` and `negative_weight_grid_fraction`. The optional `dipole_strength_density_per_cm_inverse` is present when requested from `thermal_harmonic_spectrum`.

## Tracking and periodic phase

`phase_periodic_scan(grid, ground_potential_hartree, excited_potential_hartree, transition_dipole_au, *, ground_overlaps, excited_overlaps, period=2*pi, minimum_overlap=0.65, n_points=None)` returns `PhasedPeriodicScan`. Its two overlap vectors include the last-to-first link. It exposes the two nuclear boundary strings, individual closure signs, source phase arrays and a `PhasedRotorDipole` for direct use by the nuclear solver.

`resample_periodic(samples, n_points, *, max_harmonic=None)` evaluates a trigonometric interpolant on a denser uniform period. `evaluate_rotor_samples(source_grid, samples, target_grid, *, period=2*pi, closure_sign=1)` evaluates periodic or antiperiodic samples at arbitrary angles. The latter accepts `closure_sign=-1` for a signed antiperiodic field.

`track_prepared_states` is imported from `pyscf_esd.prepared_state_tracking`. It selects two isolated physical states from candidate-root energies and signed intergeometry overlap matrices. [Root-index, overlap and phase contracts](prepared-data.md#track-states-before-building-a-surface)

The rotor-coordinate helpers `bond_rotation`, `project_torsion`, `project_spectator_modes`, `transport_bond_spectators` and `map_transported_spectators` construct analytic angular tangents, remove rigid motion and align the spectator basis. Their mass arguments are `masses_me`, in electron masses. [Rotor coordinate source](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/rotor_coordinates.py)

## Electronic derivative results

`analytic_molecular_tda_hessian(td, root_index, *, cphf_tolerance=1e-10, response_tolerance=1e-8, root_gap_tolerance=1e-5, max_cycle=150, progress=None, check_mixed_symmetry=False)` accepts the supported GPU4PySCF equilibrium LR-TDA reference. `progress` receives `(stage, completed, total)`.

`MolecularTDAHessian.hessian` is the total excited-state Cartesian Hessian in Hartree/bohr². `excitation_gradient` is the gradient of the TDA excitation gap, so add the reference gradient for a total excited-state gradient. The other fields provide `excitation_hartree`, `orbital_response_residual`, `orbital_adjoint_residual`, `root_residual`, `root_separation_hartree` and `tda_response_residual`.

Set `check_mixed_symmetry=True` to evaluate all ordered Cartesian pairs of the mixed operator term. The routine checks the largest absolute difference between swapped orders against 10⁻⁸ Hartree/bohr² before mirroring. On success, `mixed_operator_asymmetry` reports that difference, and assembly uses the same lower-triangle values as the standard calculation. The default evaluates one triangle and returns `None` for this diagnostic.

`analytic_tda_transition_dipole(td, root_index, *, phase=1.0, root_gap_tolerance=1e-5, response_tolerance=1e-8, cphf_conv_tol=1e-10, cphf_max_cycle=100)` returns `TDADipoleResult`. Its `dipole` has shape `(3,)` in e·bohr. `derivative[a, x, d]` gives the derivative of dipole component `d` with respect to nuclear coordinate `(a, x)`, in e. Additional fields report the root index, separation, root and adjoint residuals, translation error and rotation error. [Supported reference and setup](api.md#analytic-hessian-and-ht-from-a-prepared-solvated-tda-root)

The lower-level conventional RHF/CIS derivative helpers are imported from `pyscf_esd.cis_hessian`. CPU and GPU fixed-geometry VG helpers are imported from `pyscf_esd.cpu_workflow` and `pyscf_esd.gpu`, respectively. Their keyword options and derivative choices are explained in [method selection](using-methods.md).

## Observables and vibrational mixing

`spectral_line_properties(spectrum, process)` returns input-order arrays of photon-weighted strengths and direction-specific observables. Absorption provides `oscillator_strength` and `population_weighted_oscillator_strength`. Emission provides `einstein_a_s_inverse`, `population_weighted_einstein_a_s_inverse` and `population_weighted_radiant_power_w`. Populations enter once and keep the supplied normalization.

`summarize_spectral_properties(spectra, *, spectral_status=None, temperature_kelvin=None, max_dominant_lines=5, assignment_scheme=None, target_coverage=None)` returns a JSON-ready dictionary. Supply a mapping such as `{"absorption": absorption, "emission": emission}`. `assignment_scheme` selects `harmonic_quanta`, `vci_dominant_harmonic_labels` or `dvr_levels` when the corresponding labels are meaningful. [Numerical fields and interpretation](numerical-results.md)

`electronic_relaxation_properties` accepts the four cross-geometry total energies `ground_at_ground_hartree`, `ground_at_excited_hartree`, `excited_at_ground_hartree` and `excited_at_excited_hartree`, plus optional endpoint dipoles. `harmonic_model_properties` accepts an AH or VG model with optional normal-coordinate dipole derivatives and endpoint dipoles. Both report physical descriptors of the supplied model.

`mix_vibrational_states(hamiltonian_hartree, basis_transition_dipole_au)` accepts an exactly symmetric real `(n_basis, n_basis)` Hamiltonian and signed dipoles with shape `(..., n_basis, 3)`. `VibrationalMixingResult` contains ordered `energies_hartree`, eigenvectors by column, mixed Cartesian dipoles and squared strengths. The transformation acts on amplitudes, preserving interference and intensity borrowing.

## Spin-resolved public objects

The same public namespace exports `analytic_uks_triplet_endpoint`, `unrestricted_tda_vertical_spectrum`, `run_pyscf_tda_soc`, `assemble_pyscf_tda_soc`, `tda_soc_response`, `spin_orbit_phosphorescence`, `spin_orbit_dipole_derivatives` and `run_prepared_phosphorescence`.

Their result types are `UKSTripletEndpoint`, `UnrestrictedTDAVerticalSpectrum`, `PySCFTDASOC`, `TDASOCResponse`, `PhosphorescenceResult` and `VibronicPhosphorescenceResult`. The [phosphorescence and open-shell guide](phosphorescence.md) defines their state, spin, units and response conventions and supplies the associated execution examples.

## Antenna branching

`fit_antenna_branching(network, initial, *, source, targets, kind, traces,
feeding=None, fraction_points=201, yield_points=41, resolution=0.02)`
takes an `AntennaKinetics` network and a mapping from state to initial
population. It returns a plain dictionary, including per-channel curves,
the error profile and an optional physical estimate.

`estimate_feeding_yield(intermediate_signal, destination_signal)` returns
the ratio of the integrated same-band signals per absorbed photon after two
selective preparations. Both functions are exported from `pyscf_esd`.
[Input definitions and examples](antenna-branching.md)

## Inspect the installed interface

```python
import inspect
import pyscf_esd

print(pyscf_esd.__all__)
print(inspect.signature(pyscf_esd.run_vibronic))
help(pyscf_esd.thermal_harmonic_spectrum)
```

Use the installed package version alongside the documentation version selector when reproducing a calculation. Source links on this site point to the current `main` branch. Record a release tag or commit when the exact implementation matters. [Public exports](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/__init__.py)
