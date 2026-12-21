# Fit competing antenna transfer pathways

Use the optional `branching` block in a prepared `pyscf-esd antenna` input to fit a direct route and a route through an intermediate. The two routes share the supplied total donor transfer rate. A separate calibration can constrain the fraction of the intermediate that reaches the downstream state. The fit works with named states in any prepared first-order network.

## Run the two examples

From the source checkout, install the plot and SciPy extras. The example script uses SciPy for two monoexponential decay fits.

```console
python -m pip install -e ".[anharmonic,plots]"
python examples/antenna_branching_reports.py branch-inputs
pyscf-esd antenna branch-inputs/calibrated.json --output calibrated.antenna --plots
pyscf-esd antenna branch-inputs/eu-thf.json --output eu-thf.antenna --plots
```

The CLI prints the path to `antenna.json`. Open `report.html` next to that JSON to see the figures and scoring windows. Use `--no-plots` for text, HTML and numerical exports without image generation or `--verbosity 2` to see the calculation stages. Choose a new output directory for each replay.

### Calibrated synthetic control

Three synthetic optical channels supply a common amplitude scale and known detector weights. The lower-state channel contains contributions from both upper and lower states. The known direct transfer fraction is **32.5%** and the intermediate feeding yield is **70.0%**. The fit recovers both, including when the supplied feeding-yield range allows values from 55% to 85%. The shading and contour use a descriptive error margin of one percentage point in normalized RMSE.

![Calibrated fraction profile and branching versus feeding yield](assets/antenna-branching/calibrated-profile.png)

![Calibrated synthetic traces, emission contributions and residuals](assets/antenna-branching/calibrated-traces.png)

### Eu(hfa)₃(TPPO)₂ in THF

This case uses the relative traces digitized from Fig. S7. The 490 and 585 nm late windows supply the lifetimes. The 585 nm interval from 0.5 to 10 ns determines the apparent transfer weight, and each detector's gain uses only its specified later window. The 21 samples from 0.1 to 0.5 ns are withheld from the fit. The 490 and 615 nm rises are diagnostic channels that do not select the fraction. [Miyazaki et al.](https://doi.org/10.1021/acs.jpclett.4c02417) · [Supporting information](https://doi.org/10.1021/acs.jpclett.4c02417.s001)

The scenario with selective 585 nm detection and unit intermediate feeding gives **25.4%** direct transfer. Its 585 nm fit and withheld-window NRMSEs are **2.05%** and **9.30%**, respectively. The pure cascade gives **10.85%** and **12.17%** in the same windows. The source data do not independently calibrate 585 nm overlap or feeding yield, so the reported physical fraction is indeterminate. Several curves overlap at 490 and 615 nm after gain calibration. The residual panels expose the early 490 nm and late 615 nm deviations.

![Eu in THF conditional profile for selective 585 nm detection and unit feeding](assets/antenna-branching/eu-thf-profile.png)

![Eu in THF traces at 490, 585 and 615 nm with signed residuals](assets/antenna-branching/eu-thf-traces.png)

## Input contract

Add `branching` to a version 1 [prepared antenna input](antenna-kinetics.md#command-line-replay). The parent input still supplies `states`, `initial`, `rates` (or other source of the network) and `times_s`. The trace time grids are independent of the simulation grid. All times are in seconds and kinetic rates in inverse seconds.

An example block with the minimum number of points for a short channel follows. Real traces should cover the rise and decay with enough samples to separate their timescales.

```json
{
  "source": "ligand",
  "targets": ["lower", "upper"],
  "kind": "transfer",
  "feeding": {
    "kind": "relaxation",
    "loss_kind": "unobserved_decay",
    "selective_excitation": {
      "intermediate_signal": 0.014,
      "destination_signal": 0.020
    },
    "yield_bounds": [0.65, 0.75]
  },
  "traces": {
    "585 nm": {
      "times_s": [0, 5e-10, 1e-9, 2e-9, 3e-9, 5e-9],
      "signal": [0, 0.05, 0.13, 0.31, 0.38, 0.30],
      "probe": {"lower": 1.0, "upper": 0.05},
      "probe_origin": "calibrated",
      "gain": 1.0,
      "fit_window_s": [0, 3e-9],
      "checks_s": {"withheld": [3e-9, 6e-9]},
      "gaussian_fwhm_s": 30e-12,
      "signal_unit": "calibrated intensity"
    }
  },
  "fraction_points": 201,
  "yield_points": 41,
  "resolution": 0.02
}
```

- `targets` orders the direct destination first and the intermediate second. The pooled donor rate combines matching edges selected by `source`, `targets` and `kind`. Other donor exits remain fixed. The estimated fraction is conditional on the selected transfer events. The report also gives first-entry probabilities per supplied preparation.
- `feeding.kind` names the intermediate-to-destination conversion. `feeding.loss_kind` names the adjustable sink from the intermediate to `null`. At least one of these edges must carry a positive rate in the prepared input. The fit reallocates their sum and preserves the intermediate lifetime and all other exits. A supplied yield is the immediate conversion rate divided by the intermediate **total exit rate**, including the fixed exits.
- For selective excitation, use the **same resolved downstream emission band** in both preparations. Supply the integrated signal per absorbed pump photon first for direct preparation of the intermediate and then for direct preparation of the destination. Integrate the complete decay. Correct background, spectral overlap and differences in excitation selectivity before supplying the ratio. The ratio measures eventual arrival. If competing exits can subsequently reach the destination, the CLI rejects the ratio as a per-exit calibration. In that case, supply independent bounds on the immediate feeding yield. The downstream emitting population must have the same radiative response under both preparations. `yield_bounds` optionally passes a calibration range containing that ratio. Use bounds alone for a feeding yield measured by a different method, or `assumed_yield` for a conditional scenario. A feeding block without a constraint explores the accessible yield range. Omitting the whole block keeps the prepared network's feeding rates fixed.
- `probe` is a state label for a selective probe or a mapping from state labels to their relative optical responses. `probe_origin` declares those weights as `calibrated` or `assumed`. Use a fixed positive `gain` for an independently scaled channel or a disjoint `gain_window_s` to estimate one gain from a later decay region. The unit belongs to the resulting observed signal. Time zero and any background subtraction come from the prepared input.
- The response is an impulse by default. Use `gaussian_fwhm_s` for a Gaussian or provide `response` with `delays_s` and nonnegative `masses` for a sampled convolution kernel. These options are mutually exclusive. The model treats excitation causally and broadens the signal before applying the gain.
- Windows are half-open `[start, stop)` in seconds. Only traces with `fit_window_s` help select the parameters. Other channels and named `checks_s` are predicted with the chosen kinetic parameters. Increase `fraction_points` and `yield_points` to check the sensitivity to grid spacing. When the feeding yield is fixed, the fit uses a one-dimensional profile.

The objective is the square root of the mean of the fitted channels' mean squared residuals after scaling each residual by the full measured channel peak. Gain-window points and withheld points stay out of the objective. Each channel thus has equal weight regardless of how many samples it contains. The error margin is additive in this objective. The fit also checks whether small changes in fraction and yield produce distinct signals after the gain adjustment. A unique grid point on a continuous ridge leaves the physical fraction indeterminate. The profile ranges are **descriptive**. They do not encode independent noise, uncertainties in the individual probe coefficients or a confidence level. Supply narrower calibration bounds only when the underlying measurement supports them.

## Read the reports

- **Results at a glance** in `report.html` and `report.txt` distinguishes a calibrated estimate from a conditional scenario. The branching section gives partial rates, feeding yield and lifetime, detector calibration, error by channel and window, and references. Rates and yields calculated for a conditional scenario are labeled as such. The general population and photon-budget sections describe the prepared input network.
- **`branching-traces.png` and `branching-traces.svg`** compare the fitted scenario with the measured signal and both pure endpoints. Pure endpoints share the chosen feeding yield and use the same gain convention. The fitted signal can be resolved into contributions from each state when the detector sees several states. Residuals are prediction minus data as a percentage of the measured peak. Gray, blue and ochre regions mark gain, fit and check windows. Axes identify linear time or symmetric logarithmic time.
- **`branching-profile.png` and `branching-profile.svg`** show the direct-transfer profile, the range inside the descriptive margin and, when the yield varies, the two-dimensional error surface. A single profile only describes the supplied feeding yield or fixed prepared network.
- **`antenna.json`** contains the numerical result under `branching`. Use `fraction` for the calibrated point estimate and `conditional_fraction` for the scenario estimate. JSON null denotes an indeterminate or unavailable value. `branching-traces.csv` preserves the curves, state components, sample roles and residuals. `branching-profile.csv` preserves the tested fractions, yields and objective.

For current Eu/THF data, an assumed detector response, optional overlap and unknown feeding yield can trade against the direct transfer fraction. A complete optical calibration or independently measured feeding yield constrains this ambiguity. The example retains its published relative intensity scale and does not invent an independent measurement.

## Python interface

Use `fit_antenna_branching(network, initial, **branching)` with an `AntennaKinetics` object. Keys and units match the CLI block. Use `estimate_feeding_yield(intermediate_signal, destination_signal)` to evaluate a pair of calibrated areas separately. The lower-level `fit_transfer_branching` profiles one trace at fixed network rates, and `split_transfer` returns a network with a supplied split. [Python API reference](api-reference.md#antenna-branching)
