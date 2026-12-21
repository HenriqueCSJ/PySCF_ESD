# Command-line reference

`pyscf-esd` and `python -m pyscf_esd` call the same driver. Run `pyscf-esd --help` in your active environment for the installed version. The flags below are defined by [cli.py](https://github.com/HenriqueCSJ/PySCF_ESD/blob/main/src/pyscf_esd/cli.py).

```text
pyscf-esd XYZ [--output PATH] [--model auto|ah|vg] [--backend cpu|gpu]
          [--solvent NAME] [--process both|absorption|emission] [--state N]
          [--charge Q] [--basis NAME] [--xc NAME] [--fallback-xc NAME]
          [--reference-checks minima|all] [--optimizer auto|geometric|cartesian]
          [--optimization-checkpoint DIRECTORY] [--resume-optimization]
          [--root-following isolated|character]
          [--temperature K] [--sigma CM^-1] [--spectral-engine sticks|trace]
          [--trace-relative-tolerance FRACTION] [--trace-step CM^-1]
          [--coverage FRACTION] [--max-quanta N] [--max-overlaps N]
          [--harmonic-archive NPZ] [--verbosity 0|1|2|3]
pyscf-esd --replay NPZ [--output PATH] [--process both|absorption|emission]
          [--temperature K] [--sigma CM^-1] [--coverage FRACTION]
          [--spectral-engine sticks|trace] [--trace-relative-tolerance FRACTION] [--trace-step CM^-1]
          [--max-quanta N] [--max-overlaps N] [--verbosity 0|1|2|3]
pyscf-esd ic CHANNEL.npz --width CM^-1 [--kernel gaussian|lorentzian]
          [--temperature K | --level N1,N2,...] [--method correlation|explicit]
          [--output PATH] [--verbosity 0|1|2|3]
pyscf-esd isc CHANNEL.npz [CHANNEL.npz ...] --width CM^-1
          [--kernel gaussian|lorentzian] [--temperature K | --level N1,N2,...]
          [--method correlation|explicit] [--output PATH] [--verbosity 0|1|2|3]
pyscf-esd antenna MODEL.json [--output PATH] [--plots | --no-plots] [--verbosity 0|1|2|3]
```

## Geometry and output

### `XYZ`

Supply one XYZ frame to start electronic preparation. The first line gives the atom count, the second is a comment, and subsequent lines contain element symbols and three Cartesian coordinates in ångström. At least two atoms are required. Preserve atom order throughout a calculation and its prepared data.

### `--output PATH`

Fresh result directory. The default replaces the input file suffix with `.esd`. Open `report.txt` for the results and `properties.json` for their numerical values. Each report lists the line and profile files produced by this run. The driver publishes the available files and writes `diagnostics.json` last. [Physical quantities and units](numerical-results.md)

### `--harmonic-archive NPZ`

With an XYZ input, save the prepared harmonic model before anharmonic screening or the nuclear solve. Choose a file separate from the geometry and result directory, in an existing parent directory. This file survives a subsequent incomplete calculation. A successful archive write replaces a file at the same path.

### `--replay NPZ`

Recompute assigned sticks or an all-quanta profile and moments from a saved harmonic model. Use nuclear and output options with this input. The archive supplies the electronic method, state, masses and dipole model. Replay requires the base PySCF ESD package and NumPy. [Archive content and examples](prepared-data.md#save-and-replay-a-harmonic-model)

## Prepared lanthanide luminescence

The `antenna` command reads prepared transfer couplings and vibrational
inputs, radiative line data, and competing rates. It writes populations,
photon yields, time-resolved emission lines, and optional broadened
spectra to `antenna.json`, with a `report.txt` summary and CSV tables.
The offline `report.html` includes the available figures, data links and
bibliography. Install the `plots` extra to render plots as PNG and SVG.
The default renders plots when Matplotlib is available.
[Input format and units](antenna-kinetics.md#command-line-replay)

Add `branching` to fit competing transfer paths to calibrated or relative
optical traces. Both types produce the same report formats. The reports
identify conditional fits and preserve trace windows, residuals and
the error profile. See the [branching input and examples](antenna-branching.md)
or run `man pyscf-esd-antenna` where the installed manual is available.

Add a `quantification` block for first-arrival probabilities, forward and
back rates, a dark-loss budget, direct-metal and ligand-excited yields, and
a wavelength-resolved brightness analysis. For measured lifetimes and
yields, supply an `experiment` block on its own or with the kinetic model.
[Quantification and measured inputs](antenna-kinetics.md#quantify-the-antenna-effect)

Use `energy_alignment` for signed ligand-to-metal gaps and the
Tb(III) Latva diagnostic. Supply data citations in `references`.
[Energy alignment and example](antenna-kinetics.md#energy-alignment-and-the-latva-criterion)

## Prepared intersystem-crossing rates

Supply one ISC archive per final triplet. Each archive contains the harmonic mode mapping, the signed electronic gap and three complex spin–orbit coupling components, optionally with linear coupling derivatives. Use the same initial electronic surface, mode ordering and preparation for every channel included in one total. The numerical width enters the energy-conservation kernel and affects the calculated rate. Supply a Gaussian standard deviation or a Lorentzian half width at half maximum, in cm⁻¹.

```bash
pyscf-esd isc S1-T1.npz S1-T2.npz --temperature 77 --width 250 --output two-triplets.isc
```

The example assumes existing prepared archives. For a selected vibrational level use `--level` with one nonnegative occupation per initial mode, in archive order. The default is a 0 K initial state. Use `--method explicit` for small reference models and set `--initial-max-quanta`, `--final-max-quanta` and `--max-overlaps` as needed. The explicit initial cutoff applies to a thermal population.

The channel stores the final electronic minimum energy minus the initial electronic minimum energy in Hartree. The ORCA worked example gives its `DELE` in the opposite direction and in cm⁻¹. For its T₁ example, import `electronic_gap_hartree = -11548 / HARTREE_TO_WAVENUMBER`. The solver adds the difference in zero-point energies once. [ORCA anthracene example](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/esd.html#isc-td-dft-and-the-ht-effect)

The terminal and `report.txt` give the three spin components for each triplet and the sum over all supplied triplets in s⁻¹. `rates.json` records numerical convergence and the contribution of constant coupling, linear coupling and their signed interference. Exit code 2 with `status="incomplete"` means a computed rate failed its convergence test. The command always requires a new output directory.

For a triplet-to-singlet calculation, store the three normalized initial spin populations in the archive in its x, y, z spin basis order. The temperature still controls the initial vibrational distribution.

```bash
pyscf-esd isc T1-S0.npz --temperature 77 --width 250 --output reverse.isc
```

An ISC total requires common initial state, ordered modes and frequencies, energy reference, and ordered triplet spin basis. Reverse channels also require common initial spin populations. Forward channels sum all three final components for each distinct accepting triplet. A total requires one direction and unique accepting states.

## Prepared internal-conversion rates

Replay a numeric archive containing two harmonic surfaces and their derivative coupling vector. [Prepare and save a channel in Python](api-reference.md#prepared-internal-conversion)

```bash
pyscf-esd ic S1-S0.npz --temperature 300 --width 100 --output S1-S0-300K.ic
```

`--width` gives the Gaussian standard deviation in cm⁻¹, or the Lorentzian half width at half maximum with `--kernel lorentzian`. Initial preparation defaults to 0 K. Use `--level 1,0` for one selected level in a two-mode archive. Repeat `--level` and supply one `--weight` per level in the same order for an incoherent mixture. Use `--method explicit` with `--initial-max-quanta`, `--final-max-quanta` and `--max-overlaps` to check small models.

The command writes `report.txt` and `rates.json` in a new directory. The JSON records the rate in s⁻¹, preparation, signed gaps, width convention and numerical convergence diagnostics. A rate that fails its numerical convergence check is saved with `status="incomplete"` and exit code 2.

## Model and direction

### `--model {auto,ah,vg}`

Default `auto`. AH optimizes the two surfaces and uses their distinct Hessians, Duschinsky rotation and available first-order HT amplitudes. Automatic screening starts from that preparation and tests direct electronic cuts for supported anharmonic corrections. VG uses the relaxed S₀ curvature and the vertical excited-state gradient, with a constant dipole in this CLI. [Model selection](guide.md#input-and-model)

### `--process {both,absorption,emission}`

Default `both`. Each direction uses its own initial vibrational populations. Emission assumes equilibration on the emitting surface before radiative decay. A calculation requesting both directions can preserve one complete spectrum and an available partial spectrum for the other direction.

### `--backend {cpu,gpu}`

Default `cpu`. Selects the electronic preparation and derivative implementation. Both backends expose VG, AH and automatic screening with the supported electronic models. [CPU derivative scope](methods.md#geometry-and-derivative-routes) · [GPU guide](gpu.md)

## Electronic structure

### `--xc NAME`

Default `pbe0`. Functional name or expression accepted by the selected backend. The CPU gas-phase workflow supports compatible LDA/GGA functionals and hybrids, including range-separated hybrids. The analytic GPU workflow requires a supported global hybrid. Inspect the [method guide](using-methods.md#choosing-the-level-of-theory) before choosing an XC expression.

### `--basis NAME`

Default `def2-tzvpd`. PySCF basis name for real atoms with spherical all-electron orbitals.

### `--charge Q`

Default `0`. Integer total molecular charge. The automatic CLI requires an even electron count and a closed-shell reference. Open-shell and SOC workflows use the [Python interfaces](phosphorescence.md).

### `--state N`

Default `1`. One-based singlet root at relaxed S₀. The CLI requests a root window of at least five roots and at least two entries above the specified root, subject to the supported response space. Tracking qualifies the selected state at subsequent geometries. Python `target_index` is zero-based.

### `--solvent NAME`

Optional named equilibrium C-PCM solvent with `--backend gpu`. The CPU CLI rejects this option. CPU and GPU prepared response objects have separate solvent support contracts. [Selecting a solvent](using-methods.md#choosing-a-solvent)

### `--reference-checks {minima,all}`

Default `minima`. Checks internal and restricted-to-unrestricted orbital stability at the relevant optimized stationary geometries. `all` extends the checks to each electronic point. The workflow may repeat a restricted calculation to follow an internal instability while retaining its convergence criteria.

### `--fallback-xc NAME`

Optional and repeatable. Authorizes ordered functional alternatives following a verified restricted-to-unrestricted instability. Each candidate starts a fresh preparation and has its own state assignment. An unresolved stability solve does not qualify a functional switch. The report records the requested and effective settings and every reference attempt.

```bash
pyscf-esd molecule.xyz --xc pbe0 --fallback-xc cam-b3lyp \
  --reference-checks all --output reference-check.esd
```

## Geometry optimization and state following

### `--optimizer {auto,geometric,cartesian}`

Default `auto`. It selects the geomeTRIC internal-coordinate optimizer when the package is available and the input geometry is nonlinear with at least eight atoms. Small or nearly linear geometries use the Cartesian optimizer. For an explicit choice, use `cartesian` for the built-in Cartesian optimizer or `geometric` to require geomeTRIC. Both routes use the same electronic gradients and endpoint qualification. The diagnostics record the selected optimizer and reason.

### `--optimization-checkpoint DIRECTORY` and `--resume-optimization`

Save the latest accepted geometry, gradient and electronic anchor for each optimization stage. To recover, use the same XYZ, electronic and optimizer settings, state-following policy, and numerical library versions. Use the same checkpoint directory and a new result directory. The workflow reconstructs the stored electronic state, verifies the saved energy and gradient, and starts a new optimizer history from that geometry. Keep the checkpoint directory separate from the input, result directory and harmonic archive. With `--fallback-xc`, each functional gets its own subdirectory. Resume verifies the ordered functional plan and library versions before continuing with the recorded functional and stability settings.

### `--root-following {isolated,character}`

Applies to AH and automatic models with excited-state optimization. The default `isolated` preserves the root's energy rank during optimization. The opt-in `character` follows the tracked state through intermediate geometries and accepts rank changes when the shorter links qualify the state and its phase. Ambiguous matches and unresolved near-degeneracies stop the run. Derivatives still require a locally isolated state. `--state` always selects the root at relaxed S₀.

## Temperature and broadening

### `--temperature K`

Default `0.0`. Finite nonnegative temperature in kelvin for the initial nuclear populations in each requested direction. Converged hot-band populations can require larger vibrational bases. Supported anharmonic routes also evaluate their finite-temperature coverage.

### `--sigma CM^-1`

Default `50.0`. Finite nonnegative Gaussian standard deviation in cm⁻¹. Set `0` for sticks alone with the stick engine or moments alone with the trace engine. For 80 cm⁻¹ FWHM use `33.9728720115`. The width applies to the profile and its peak position. Unbroadened moments use the native transition energies. [Comparison guide](spectral-comparison.md)

### `--spectral-engine {sticks,trace}`

Default `sticks`. It grows an assigned vibrational basis under the nuclear convergence budgets below. Choose `trace` for AH, VG or harmonic archive replay to evaluate the thermal ensemble over all harmonic quanta. Automatic screening can use the trace when it qualifies a harmonic model. If it selects an anharmonic correction, request the stick engine for that calculation.

```bash
pyscf-esd molecule.xyz --model ah --harmonic-archive model.npz --spectral-engine trace --output trace.esd
pyscf-esd --replay model.npz --temperature 298.15 --sigma 40 --spectral-engine trace --output trace-298K.esd
```

The trace writes wavenumber profiles and absolute densities when the requested grid qualifies. The signed grid retains Gaussian tails across zero. The wavelength CSV uses positive wavenumbers, with density per nm converted by the Jacobian `wavenumber² / 10⁷`. Oscillator strength, vacuum photon rate and vacuum radiant power use the original positive photon energies before broadening. The trace provides no stick assignments. `properties.json` records the grid and moment statuses separately, together with all-line moments, qualified positive-photon moments and their error estimates.

### `--trace-relative-tolerance FRACTION` and `--trace-step CM^-1`

The relative tolerance defaults to `1e-6` and applies separately to each unbroadened positive-photon moment. A withheld value is written as null. Absorption oscillator strength requires M1, the emission rate requires M3, and emission power requires M4. The optional profile step is positive and smaller than half the Gaussian sigma. The default step is the Gaussian FWHM divided by 80. Grid and moment qualification use independent tests.

## Nuclear convergence budgets

These options govern the stick engine. The harmonic trace bypasses the quanta and overlap budgets.

### `--coverage FRACTION`

Default `0.995`. Fraction strictly between zero and one. Harmonic qualification applies it to initial population, dipole closure and the positive-photon moments for absorption, radiative rate and power. [Convergence diagnostics](troubleshooting.md#nuclear-basis-and-rate-convergence)

### `--max-quanta N`

Default `32`. Nonnegative ceiling on the adaptive vibrational cutoff. For the harmonic basis, the cutoff limits the total number of quanta over all modes. The solver chooses separate initial and final cutoffs within this ceiling.

### `--max-overlaps N`

Default `250000`. Positive limit on the number of initial–final overlaps considered by an adaptive attempt. The initial and final basis sizes multiply. The solver searches affordable cutoff pairs and can retain the best available partial result when the requested coverage cannot be reached.

## Informational flags

`--help` or `-h` prints usage and exits. `--version` prints the installed package version. An uninstalled source tree may report `source` through the package metadata fallback.

### Progress verbosity

Use `--verbosity` with an integer from 0 to 3 on XYZ runs, harmonic replay, `ic`, `isc`, and `antenna`. Put the flag after the subcommand name when using one.

| Level | Progress display |
| --- | --- |
| 0 | Final output and any errors. |
| 1 (default) | Timed stages and total elapsed time. |
| 2 | Adds workflow-specific details such as geometry steps, spectral basis attempts, and channel qualification. |
| 3 | Adds native PySCF logging when the workflow runs an electronic calculation. |

Progress and errors go to stderr. Stdout carries the spectral or rate summary followed by its report path, or the path to `antenna.json` for `antenna`. Every level writes the same kinds of result files.

```bash
pyscf-esd examples/water.xyz --model vg --basis '6-31+g*' --verbosity 2 \
  --output water-vg.esd > summary.txt 2> progress.log
```

## Exit status and recoverable output

Exit code 0 means the requested workflow completed. Exit code 2 represents rejected arguments, missing dependencies, a failed preparation, or incomplete numerical coverage. A recorded incomplete workflow writes `status="incomplete"` and a reason to `diagnostics.json`. Filesystem or early input failures may occur before that file can be written.

Output carrying `_partial` in its name describes the retained lines with their recorded coverage. A trace with an unavailable requested grid or unqualified required moment exits with code 2 and keeps the available results. An available profile can accompany a withheld integrated rate. To restart an optimization, use a checkpoint directory and a fresh result directory. [Recovery and troubleshooting](troubleshooting.md)
