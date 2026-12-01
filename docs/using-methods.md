# Choosing and running a method

This guide covers absorption and fluorescence, from electronic method and solvent selection to prepared nuclear models. The [GPU guide](gpu.md) develops the analytic GPU workflow. [Phosphorescence and open-shell calculations](phosphorescence.md) have their own electronic preparation and spin-dependent observables. Use the [command-line reference](command-line.md) for every CLI default and the [API reference](api-reference.md) for parameter and array contracts.

Install the package with the `.[workflow]` extra as shown in the [quick start](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/README.md#quick-start). The same installation provides the CLI and the Python entry points below.

In a PySCF script, use `from pyscf import esd`. The [`esd.run(mol, ...)` example](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/README.md#use-as-a-pyscf-module) starts from an existing `pyscf.gto.Mole`. Core APIs such as `esd.run_prepared_ah` and `esd.solve_dvr` are also available through the module.

| What you want to run | Entry point |
| --- | --- |
| Automatic CPU workflow with anharmonic screening | [`--model auto`](#from-a-single-xyz) |
| CPU adiabatic Hessian (AH) with Duschinsky rotation and Herzberg–Teller (HT) | [`--model ah`](#from-a-single-xyz) |
| CPU vertical gradient (VG) with a constant dipole | [`--model vg`](#from-a-single-xyz) |
| Explicit finite differences for HT or excited-state curvature | [`run_cpu_vibronic`](#explicit-central-differences-on-cpu) |
| Analytic VG, AH and automatic screening on NVIDIA GPU | [`--backend gpu`](#gpu-vg-ah-and-automatic-screening) |
| SF-TDA roots, optical transitions and analytic gradients | [`solve_spin_flip_tda`](#spin-flip-tda-on-gpu) |
| Analytic Hessian and HT derivative for isolated LR-TDA/C-PCM roots | [Prepared C-PCM derivatives](#analytic-derivatives-for-prepared-c-pcm-roots) |
| AH with custom electronic data or selected FC, HT and Duschinsky terms | [`run_prepared_ah` and `harmonic_spectrum`](#spectra-from-prepared-electronic-data) |
| All-quanta profiles and moments for harmonic spectra | [`--spectral-engine trace`](#all-quanta-harmonic-profiles-and-moments) |
| DVR, thermal rotor plus harmonic spectators, coupled modes | [Prepared anharmonic models](#prepared-anharmonic-models) |

Use the [numerical output guide](numerical-results.md) for radiative rates, lifetimes, oscillator strengths, mode analysis, and reading the CLI or Python results.

The [unrestricted DFT and phosphorescence guide](phosphorescence.md) shows the prepared UKS derivatives, spin-conserving UKS/TDA vertical spectra, and spin–orbit AH emission APIs. Use `esd.tda_soc_response` for full-space intensity borrowing and gas-phase analytic spin-vibronic Herzberg–Teller slopes. The [77 K solvent benchmark](phosphorescence.md#dielectric-and-linewidth-controls) uses a Condon C-PCM control with the same broadening as the gas calculation.

## From a single XYZ

```bash
pyscf-esd molecule.xyz --model auto --output automatic.esd
pyscf-esd molecule.xyz --model ah --temperature 298 --sigma 33.972872 --output ah.esd
pyscf-esd molecule.xyz --model vg --process absorption --state 2 --sigma 0 --output vg.esd
```

- **`auto`** starts from the two relaxed minima and screens direct electronic cuts. It retains AH when the cuts qualify as harmonic and applies the qualified local anharmonic model when corrections are needed. The [finite-temperature checks](#finite-temperature-anharmonicity) determine whether the requested temperature is covered. If the sampled potential or vibrational budget is insufficient, the run reports why it is incomplete. Request `ah` to choose the harmonic model explicitly.
- **`ah`** uses separate curvatures at the two minima and maps their normal coordinates through the Duschinsky matrix. The linear HT dipole term interferes with the constant-dipole Franck–Condon (FC) term. The CPU DFT route uses analytic gradients and ground-state curvature. It obtains excited-state curvature and HT by fitting displaced gradients and signed dipoles and checking the fits at independent points. The pure-HF control can use conventional RHF–CIS analytic derivatives when the dense response fits memory.
- **`vg`** optimizes the ground state and uses its curvature and the vertical excited-state gradient to define two displaced harmonic surfaces of equal curvature. The CLI uses a constant dipole.

Supply a closed-shell XYZ in ångström and a new output directory. Defaults are PBE0/def2-TZVPD, the first singlet root at the relaxed ground geometry, both spectra and 0 K. `--state` is one-based. Python `target_index` is zero-based. `--sigma` is a Gaussian standard deviation in cm⁻¹. The second command uses 80 cm⁻¹ FWHM via `FWHM = 2 sqrt(2 ln 2) σ`. Zero requests the unbroadened results.

Use `--xc`, `--basis` and `--charge` for the electronic model, `--reference-checks all` to test the reference at every electronic point, and repeat `--fallback-xc XC` for ordered alternatives in the supported recovery path. `--max-quanta` and `--max-overlaps` bound the stick calculation. Run `pyscf-esd --help` for the full list. Check `diagnostics.json` for state assignments, the derivative route and per-spectrum completion. See the [output files](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/README.md#output) for spectra and observables.

### Optimize and resume a geometry

```bash
pyscf-esd molecule.xyz --model ah --optimizer geometric \
  --optimization-checkpoint ah-optimization --output ah.esd
pyscf-esd molecule.xyz --model ah --optimizer geometric \
  --optimization-checkpoint ah-optimization --resume-optimization --output ah-resumed.esd
```

The paired commands use geomeTRIC. The default automatic selection uses Cartesian steps for small or nearly linear inputs and selects geomeTRIC for suitable nonlinear systems when the package is installed. The checkpoint retains the latest accepted geometry and electronic anchor by stage. Resume verifies the numerical library versions and validates that anchor before starting a fresh optimizer history. An AH or automatic run can opt into `--root-following character` to allow independently checked changes of energy rank during the excited optimization. The selected state still needs local isolation for its derivatives. [Optimizer, restart and tracking flags](command-line.md#geometry-optimization-and-state-following)

### All-quanta harmonic profiles and moments

```bash
pyscf-esd molecule.xyz --model vg --spectral-engine trace --temperature 300 --sigma 40 --output vg-profile.esd
pyscf-esd --replay model.npz --spectral-engine trace --temperature 300 --sigma 0 --output moments.esd
```

Use `spectral_engine="trace"` with `run_vibronic`, `run_prepared_ah` or `run_harmonic_archive`. For profiles, pass `sigma_cm_inverse` in cm⁻¹. Zero requests moments alone. `result.profiles` contains the sampled Gaussian profiles by direction and `result.moments` contains the unbroadened all-line and positive-photon moments. These outputs use the same FC or affine HT operator, Duschinsky map and absorption/emission conventions as the stick route. Choose the stick engine when individual vibrational assignments are needed.

The signed all-line moments include zero and negative photon energies. The solver reports positive-photon moments when its cutoff and numerical error estimates meet the requested relative tolerance for that order. A missing rate or power can accompany an available profile. The profile weights absorption by photon energy, emission by its cube and radiant power by its fourth power before applying the normalized Gaussian. Use the separate grid and moment statuses when reading the exported quantities. [Trace options and output](command-line.md#temperature-and-broadening)

## Choosing the level of theory

Select the functional, orbital basis and vibrational model independently for the target state and observable. For a quantitative excited-state benchmark, a polarized triple-zeta basis is a practical starting point. Check the effect of extra polarization or diffuse functions when the state or property calls for them, especially for spatially extended states. Double-zeta calculations are inexpensive workflow controls. Quantitative use requires a basis sensitivity check on the observables being reported.

Change one input at a time when measuring basis or functional sensitivity. Track the electronic state by character or overlap throughout the comparison. Check the quantities that enter the final observable, such as the 0–0 energy, relaxed geometries and vibrational progression, and use an independent reference when available. These examples vary the basis and functional separately for the same gas-phase harmonic model.

```bash
pyscf-esd molecule.xyz --backend cpu --xc pbe0 --basis def2-TZVPP --model ah --output pbe0-tzvpp-ah.esd
pyscf-esd molecule.xyz --backend cpu --xc pbe0 --basis def2-QZVPP --model ah --output pbe0-qzvpp-ah.esd
pyscf-esd molecule.xyz --backend cpu --xc b3lyp --basis def2-TZVPP --model ah --output b3lyp-tzvpp-ah.esd
```

Use PySCF functional aliases such as `pbe`, `pbe0`, `b3lyp` and `cam-b3lyp` with PySCF basis names. The automatic CPU DFT workflow requires a closed-shell all-electron reference and LDA or GGA XC with the required LibXC derivatives. This includes compatible global and range-separated hybrids. The native analytic GPU workflow and the prepared analytic C-PCM derivatives require a supported global hybrid. Native analytic SOMF slopes use global LDA/GGA response on an all-electron gas-phase RKS/TDA reference. Meta-GGA, nonlocal correlation, empirical dispersion and ECPs are outside the automatic DFT workflow. [PySCF functional aliases](https://pyscf.org/user/dft.html#predefined-xc-functionals-and-functional-aliases) · [PySCF basis names](https://pyscf.org/user/gto.html#basis-set) · [GPU requirements](gpu.md)

For other levels of theory, use the prepared workflows with independently computed electronic inputs. For ISC, `prepare_isc_channel` accepts stationary geometries with supplied energies, gradients, Hessians and SOC in the documented conventions. Use the same ordered atoms and isotopes and a common electronic energy reference. Supply the SOC and its derivatives in the same spin basis and electronic phase. [Prepared spectra](prepared-data.md#reuse-two-completed-minima) · [Prepared ISC](api-reference.md#prepared-intersystem-crossing)

Use `--charge 2` for a closed-shell dication or `--state 2` for the second singlet at the relaxed ground geometry. In Python, `Settings` from [`pyscf_esd.cpu`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/cpu.py) exposes `nstates`, `grid_level`, and the SCF and response tolerances. Pass it to [`run_vibronic`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/workflow.py) with coordinates in bohr.

```python
from pyscf_esd import run_vibronic
from pyscf_esd.cpu import Settings

def gas_phase_spectra(symbols, coordinates_bohr):
    settings = Settings(basis="def2-TZVPD", xc="pbe0", nstates=6, grid_level=4)
    return run_vibronic(symbols, coordinates_bohr, settings, model="ah", target_index=0)
```

## Choosing a solvent

Use `--backend gpu --solvent cyclohexane` from XYZ or `backend="gpu", solvent="cyclohexane"` in `esd.run`. Examples include `water`, `n-hexane` and `acetonitrile`. Named solvents use the [PySCF solvent parameters](https://pyscf.org/user/solvent.html#solvent-parameters). With prepared inputs, set `mf.with_solvent.eps` to override the static dielectric constant. Solvent selection changes the electronic calculation. The ESD temperature controls the vibrational populations.

```python
from gpu4pyscf import dft

def prepare_equilibrium_tda(mol, solvent="cyclohexane", *, xc="pbe0", nstates=5, eps=None):
    # mol is a PySCF Mole with the desired geometry, charge and all-electron basis.
    mf = dft.RKS(mol, xc=xc).density_fit().PCM(solvent)
    mf.with_solvent.method = "C-PCM"
    if eps is not None:
        mf.with_solvent.eps = eps
    mf.grids.prune = None
    mf.small_rho_cutoff = 0.0
    mf.cphf_grids = mf.grids
    mf.kernel()
    td = mf.TDA(equilibrium_solvation=True)
    td.nstates = nstates
    td.kernel()
    return td
```

This prepares the response at the supplied geometry. For AH, use the relaxed S₀ and tracked excited-state minima under the same electronic and solvent model. Follow the [analytic derivative example](#analytic-derivatives-for-prepared-c-pcm-roots) and the [prepared AH example](#spectra-from-prepared-electronic-data) to build the spectrum. Other models available in PySCF, including SMD and nonequilibrium PCM, are outside this analytic derivative route.

## Explicit central differences on CPU

Supply symbols and coordinates in bohr at a stationary S₀ geometry. `include_ht=True` differentiates phase-aligned dipoles. `compute_excited_hessian=True` independently differentiates analytic excited-state gradients. Both use central differences with state tracking. The ground Hessian is analytic.

```python
from pyscf_esd.cpu import Settings
from pyscf_esd.cpu_workflow import run_cpu_vibronic

def numerical_vg(symbols, coordinates_bohr):
    return run_cpu_vibronic(
        symbols, coordinates_bohr, Settings(basis="def2-SVP", xc="pbe0", nstates=5),
        target_index=0, include_ht=True, compute_excited_hessian=True,
        step_bohr=0.005, checkpoint_dir="fd-checkpoints",
    )
```

Inspect `result.normal_dipole_derivatives_au` and `result.excited_hessian_hartree_per_bohr2`. `result.spectrum(process="absorption")` includes available HT by default. Set `include_ht=False` on the spectrum call for a constant dipole. The spectrum retains the VG curvatures. The optional excited-state Hessian describes S₁ at the **supplied S₀ geometry**. AH uses S₁ curvature at the relaxed S₁ geometry. See the [CPU workflow API](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/cpu_workflow.py).

## GPU VG, AH and automatic screening

Follow the [GPU4PySCF installation instructions](https://pyscf.org/user/gpu.html#installation). The main command and PySCF module support all three models on this backend.

```bash
pyscf-esd molecule.xyz --backend gpu --model ah --temperature 298 --output gpu-ah.esd
```

```python
from pyscf import esd

def gpu_spectra(mol):
    return esd.run(mol, backend="gpu", model="ah", xc="pbe0")
```

AH follows the same closed-shell singlet through both geometry optimizations, computes analytic Hessians at the minima, and projects the signed analytic transition-dipole derivative at S₀ onto its normal modes. Absorption and fluorescence use the shared Duschinsky and linear HT model. The differentiations include the moving XC quadrature and DF response. Failure of a derivative or state-continuity check ends the GPU run with its reason. The automatic model can sample electronic energies and dipoles for nuclear anharmonicity on the GPU. These surface samples are distinct from numerical estimates of electronic derivatives.

The electronic workflow uses CUDA for GPU4PySCF response calculations and host routines for parts of derivative assembly, state tracking and the nuclear calculation. For the original direct-J/K VG route at a **supplied stationary ground geometry**, use the single-geometry API below.


```python
from pyscf_esd.cpu import Settings
from pyscf_esd.gpu import run_gpu_vibronic

def gpu_vg(symbols, coordinates_bohr):
    model = run_gpu_vibronic(
        symbols, coordinates_bohr, Settings(basis="def2-SVP", xc="pbe0", nstates=5),
        target_index=0,
    )
    return model.spectrum(process="emission")
```

See the [GPU backend](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/gpu.py) and the [water benchmark driver](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/examples/validate_water_gpu.py).

## Spin-flip TDA on GPU

Use GPU4PySCF with `gpu4pyscf.tdscf.uks.SpinFlipTDA` and a converged, double-precision GPU UKS reference with `mol.spin = 2`. For example, start with `gpu4pyscf.dft.UKS(mol, xc="pbe0").density_fit()` and converge it with `uks.kernel()`. Check the auxiliary triplet reference and identify the physical roots by spin and electronic character. The wrapper checks orbital and response residuals and uses orbital-relaxed optical moments. The optical response requires third-order XC derivatives.

```python
from pyscf_esd.gpu_spin_flip import solve_spin_flip_tda, spin_flip_tda_gradient

def sf_roots(uks):
    return solve_spin_flip_tda(uks, nroots=8)

def sf_transition(sf, lower, upper):
    # lower and upper are assigned physical states, indexed from zero.
    gap_hartree = float(sf.e[upper] - sf.e[lower])
    dipole_au = sf.transition_dipole(ref=lower + 1, state=upper + 1)[0]
    lower_gradient = spin_flip_tda_gradient(sf, lower)
    upper_gradient = spin_flip_tda_gradient(sf, upper)
    return gap_hartree, dipole_au, lower_gradient, upper_gradient
```

The SF eigenvalues are offsets from the auxiliary triplet. Physical root `i` has total energy `float(uks.e_tot) + float(sf.e[i])`. The gradients already differentiate those totals and have units Hartree/bohr. Optical labels are **one-based**, and gradient indices are **zero-based**. Choose the root count within the response dimension.

The [SF API](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/gpu_spin_flip.py) operates at a supplied geometry. For a path, the [prepared tracking API](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/prepared_state_tracking.py) propagates state assignments and phases from caller-supplied signed state overlaps. A complete SF run from XYZ through relaxed minima, curvatures and spectra is a user-assembled workflow.

## Analytic derivatives for prepared C-PCM roots

Supply solved, isolated singlet roots of GPU4PySCF restricted LR-TDA in vacuum or equilibrium linear-response C-PCM, a real global hybrid LDA/GGA functional and a shared RKS and CPHF grid with `small_rho_cutoff = 0`. The analytic Hessian requires a spherical all-electron basis, Coulomb-metric DF for J and K, fourth XC derivatives and a matching SWIG cavity when solvent is present. See the [installation note](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/README.md#default-and-options) for `PYSCF_ESD_LIBXC_LXC` and the [integration test setup](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/tests/test_molecular_tda_hessian.py) for the grid and cavity. Solve through at least one root above the target or provide the complete occupied–virtual spectrum.

```python
from pyscf_esd import analytic_molecular_tda_hessian, analytic_tda_transition_dipole

def endpoint_response(td_at_s0, root_at_s0, td_at_s1, root_at_s1, phase_at_s0):
    curvature = analytic_molecular_tda_hessian(td_at_s1, root_at_s1)
    dipole = analytic_tda_transition_dipole(td_at_s0, root_at_s0, phase=phase_at_s0)
    return curvature, dipole
```

Use zero-based indices for the same tracked excited state at the two geometries. `phase_at_s0` is `+1` or `-1` and acts on both the transition dipole and its derivative. `curvature.hessian` is the **total** excited-state Hessian in Hartree/bohr². Add `curvature.excitation_hartree` and `curvature.excitation_gradient` to the matching RKS reference energy and gradient at the excited geometry. The Cartesian `dipole.derivative` has axes (atom, displacement Cartesian, dipole Cartesian) and units e, the derivative of e·bohr with respect to bohr. See the [Hessian](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/molecular_tda_hessian.py) and [dipole](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/tda_dipole.py) APIs.

## Spectra from prepared electronic data

Give [`adiabatic_hessian`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/pyscf_adapter.py) two stationary PySCF `Mole` objects with matching atom order, their Hessians in Hartree/bohr², total energies in Hartree on a common reference and total gradients in Hartree/bohr. It constructs the mass-weighted normal modes, the Duschinsky matrix and the harmonic 0–0 energy. Here is how to connect the analytic dipole output above to AH.

```python
import numpy as np
from pyscf_esd import run_prepared_ah
from pyscf_esd.pyscf_adapter import adiabatic_hessian

def prepared_spectra(mol0, mol1, h0, curv1, e0, e_ref1, g0, g_ref1, dipole):
    parameters = adiabatic_hessian(
        mol0, mol1, h0, curv1.hessian,
        ground_energy_hartree=e0, excited_energy_hartree=e_ref1 + curv1.excitation_hartree,
        ground_gradient=g0, excited_gradient=g_ref1 + curv1.excitation_gradient,
    )
    dmu_dq = np.einsum(
        "qax,axd->qd", parameters.ground_cartesian_mode_derivatives_au, dipole.derivative,
    )
    return run_prepared_ah(
        parameters, dipole.dipole, electronic_method="DF-PBE0/TDA, equilibrium LR C-PCM",
        dipole_derivatives_au=dmu_dq, temperature_kelvin=298,
    )
```

The label should match the electronic method actually used. Use the signed length-gauge dipole and its derivative in the S₀ Cartesian frame and gauge. `result.spectra["absorption"]` and `result.spectra["emission"]` contain sticks. Omit `dipole_derivatives_au` for FC only. To control Duschinsky mixing, [`harmonic_spectrum`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/harmonic.py) accepts `rotation=None` for an identity transform while keeping the other inputs. Pair the modes consistently for such a control. [`thermal_harmonic_spectrum`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/thermal_separable.py) computes a broadened all-quanta FC/HT profile. For these low-level harmonic calls use the signed final-minus-initial 0–0 gap and the dipole data in the initial-state normal coordinates. The signed gap for emission is negative. Use [the line-property API](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/spectral_properties.py) for oscillator strengths and photon emission rates from sticks.

## Finite-temperature anharmonicity

```bash
pyscf-esd molecule.xyz --model auto --temperature 298 --process both --output thermal-auto.esd
```

In Python, use `esd.run(mol, model="auto", temperature_kelvin=298)`. Thermal absorption uses the initial vibrational populations on S₀. Thermal emission uses the corresponding populations on the emitting surface. Populating levels above the vibrational ground state opens hot bands and can shift the spectral envelope. Finite-temperature anharmonic vibronic spectra can also be calculated with other methods, including thermofield wavepacket dynamics. [Finite-temperature anharmonic vibronic spectra](https://doi.org/10.1063/5.0187823)

- **One-mode direct DVR.** The solver sums the Boltzmann weights of all eigenvalues on the sampled grid. It checks the partition against grid refinement and an independently enlarged domain and requires the thermal population to be confined below the walls of the sampled initial well. A shallow well can qualify at 0 K and fail at higher temperature.
- **Local VCI.** The solver takes the lowest variational energies in order and independently assigns harmonic labels. The initial quanta budget sets how many energy ranks to include. Soft-mode labels can carry more quanta than that cutoff. The fitted potential uses tapered cubic and quartic corrections with harmonic confinement outside the fitted region. An operator lower bound limits the omitted Boltzmann weight. The result uses conservative normalization and checks that retained levels and their relative populations are stable under basis enlargement and an alternate taper. The bound concerns the tapered model and numerically converged retained levels.

Read `diagnostics.anharmonic.spectrum.<direction>.thermal_partition` in `diagnostics.json` for partition evidence. The automatic workflow also checks initial population coverage and final dipole-strength closure. It increases the requested vibrational range subject to `--max-quanta` and `--max-overlaps` and reports incomplete coverage when necessary. The checks add nuclear calculations and, for direct DVR domain enlargement, may sample more energies and dipoles. They use no displaced electronic derivative estimates.

Large-amplitude periodic motion, multiple wells, and dissociating surfaces require appropriate nuclear models. For periodic torsion with harmonic spectators at finite temperature, use the prepared rotor below.

## Prepared anharmonic models

[`solve_dvr`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic_dvr.py) takes a uniform grid and sampled potential in Hartree. Choose a Dirichlet boundary for a mass-weighted inversion cut or a periodic or antiperiodic boundary for an angle in radians. For an angle use the inverse moment of inertia as `kinetic_coefficient`, with inertia in electron-mass·bohr². Use a common energy reference for both potentials. [`anharmonic_spectrum`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic.py) combines the levels with a constant or coordinate-dependent signed dipole and optional harmonic spectators.

### Thermal torsion

[`phase_periodic_scan`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic_sampling.py) takes uniform angle samples without a duplicate endpoint. The signed overlaps must link every pair of adjacent states including the link back to the original first point. The two closure signs set the nuclear boundary conditions and the product sign of the dipole over one period. This synthetic example runs with zero electronic calculations.

```python
import numpy as np
from pyscf_esd import phase_periodic_scan, solve_dvr, thermal_separable_spectrum

theta = np.linspace(0.0, 2 * np.pi, 96, endpoint=False)
v0 = 0.001 * (1 - np.cos(3 * theta))
v1 = 0.08 + 0.002 * (1 - np.cos(3 * theta - 0.5))
zeros = np.zeros_like(theta)
mu = np.column_stack((0.1 + 0.02 * np.cos(theta), zeros, zeros))
scan = phase_periodic_scan(
    theta, v0, v1, mu, ground_overlaps=np.ones(theta.size), excited_overlaps=np.ones(theta.size),
)
kinetic = 1 / 20_000.0
s0 = solve_dvr(scan.grid, scan.ground_potential_hartree, boundary=scan.ground_boundary,
               kinetic_coefficient=kinetic, n_levels=theta.size)
s1 = solve_dvr(scan.grid, scan.excited_potential_hartree, boundary=scan.excited_boundary,
               kinetic_coefficient=kinetic, n_levels=theta.size)
options = dict(transition_dipole_au=scan.transition_dipole, temperature_kelvin=298,
               fwhm_cm_inverse=80)
absorption = thermal_separable_spectrum(s0, s1, process="absorption", **options)
emission = thermal_separable_spectrum(s1, s0, process="emission", **options)
```

The result provides `wavenumber_cm_inverse` and `photon_weighted_density_per_cm_inverse`. The [thermal solver API](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/thermal_separable.py) describes physical-unit conversion and accepts `spectators`. Put the emitting surface first and reverse the spectator mapping for emission.

To assemble a molecular problem, use the [separable rotor assembler](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/examples/assemble_separable_rotor.py) with a JSON document containing the three tracked cuts (`ground`, `excited` and `midpoint`), masses in amu, and zero-based `axis_atoms` and `moving_atoms`. For the assembler, each cut **includes** the repeated endpoint. The surface cuts contain absolute energies, sequential signed overlaps, a duplicate-to-first closure overlap and one stationary geometry with its analytic Hessian. The midpoint cut supplies Cartesian dipoles and signed links for each of the two states separately. The assembler documents the exact fields and units. With Matplotlib installed:

```bash
python examples/assemble_separable_rotor.py cuts.json --output rotor-298 \
    --temperature 298 --fwhm 80 --dvr-grids 256 512
```

### Coupled modes and tunneling

[`SineGalerkin2D`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic_plane.py) and [`SineDVR3D`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/anharmonic_volume.py) accept prepared multi-coordinate potentials. The [formaldehyde driver](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/examples/validate_h2co_3d.py) shows the double-well and dipole inputs. [`mix_vibrational_states`](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/vibrational_mixing.py) accepts a symmetric vibrational Hamiltonian in Hartree and signed Cartesian transition dipoles in the same basis. Couplings mix the amplitudes before squaring, retaining intensity borrowing and interference. The [benzene coupling driver](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/examples/validate_benzene_spectator_mixing.py) shows how to use prepared cuts.

### Separable anharmonic nonradiative rates

Build the active transition measure with `positive_transition_spectrum` and pass it to `run_separable_nonradiative`. This evaluates a Gaussian Golden Rule rate with explicitly anharmonic active coordinates and thermal harmonic spectators. Supply the same gap reference to both calls. Use `"surface_centers"` for an electronic gap and `"origin"` for the 0–0 gap of the combined system.

```python
from pyscf_esd.nonradiative_spectral import run_separable_nonradiative

result = run_separable_nonradiative(
    active,
    spectators=spectators,
    gap_reference="surface_centers",
    sigma_cm_inverse=50.0,
    spectator_temperature_kelvin=298.0,
)
rates_by_component = result.rate_s_inverse[-1]
```

The active transition operator carries all supplied coordinate and momentum dependence. The harmonic spectators contribute vibrational energy and overlap, including Duschinsky rotation within their subspace. The model assumes separable active and spectator potentials and an active-space transition operator. The integration estimate and the omitted final active-level bound refer to the supplied finite active basis. Compare active partitions and basis sizes when judging the influence of the anharmonic coordinates.

### Selecting active modes for IC and ISC

Use `run_nonradiative` for a prepared IC or ISC channel. It evaluates the full harmonic reference and uses supplied cubic and quartic terms to propose an active space. Supply the terms in signed, mass-weighted initial normal coordinates. The coefficients are in Hartree divided by the corresponding powers of the coordinates, and each expansion is centered at its own surface minimum expressed in the common frame. Mixed terms and the mode-resolved SOC or derivative coupling inform the selection.

```python
from pyscf_esd import ISCBroadening, load_isc_channel, run_nonradiative

channel = load_isc_channel("channel.npz")
result = run_nonradiative(
    channel,
    broadening=ISCBroadening(kind="gaussian", width_cm_inverse=50.0),
    initial_residual=initial_residual,
    final_residual=final_residual,
)
```

The partition is checked against the full harmonic rate using the same supplied channel, populations and linewidth before the anharmonic result can be preferred. The result records the selected modes, the harmonic baseline, a hybrid result when evaluated, and the reason for the model choice. Supply only the prepared channel and broadening to obtain the baseline with anharmonicity unassessed. The experimental comparison tests physical applicability under matched conditions. The harmonic partition check addresses the numerical effect of the model reduction on the specified channel.

## Replaying a benchmark

The [CF₃NO replay](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/examples/replay_cf3no_thermal.py) assembles the retained PBE0/TDA and SF-TDA cases at 298 K and 80 cm⁻¹ FWHM. PBE0/TDA is the replay default and `--method sf-tda` selects spin flip. Run the script with `--help` for its archive and output arguments. The public repository includes the article and selected plots. This replay and some molecule-specific drivers require separate electronic calculation archives. The generic APIs accept your own data, and the [synthetic rotor check](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/examples/validate_anharmonic_rotor.py) runs without the archives.
