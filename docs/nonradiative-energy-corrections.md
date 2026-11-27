# Geometry-screened energy corrections for IC and ISC

This prepared-channel method estimates how local anharmonic vibrational energies affect internal conversion (IC) and intersystem crossing (ISC) from the vibrational ground state. The corrected rate uses the same all-mode harmonic transition strengths and coupling operators, with selected vibrational energies obtained from one-dimensional potential cuts.

## Assess modes and calculate rates

1. Prepare the harmonic IC and ISC channels with ordered modes, signed electronic couplings and energies for the tracked states. Check the excitation energies and coupling inputs independently where references are available. Use experiment to evaluate the predictions.
2. Select modes using displacements and their relevance to the coupling and vibrational overlaps. Supply the mode's zero-based index, energies in Hartree, coordinates in signed multiples of the harmonic ground-state RMS for a constant-mass coordinate, and a mask of independent held-out points. Include the Cartesian geometry at zero and at every sampled point, with all positions in a consistent length unit. Declare the zero-based pairs of atoms whose bond lengths should stay approximately fixed along the intended coordinate. Protect bonds that should remain intact during a bend or torsion. A deliberately sampled stretching mode needs a different set of protected bonds.
3. Call `pyscf_esd.anharmonic_energy.assess_anharmonic_energy_mode` for each proposed correction. It checks the distortion of every protected bond at every supplied sample using `abs(sample_length / reference_length - 1)`. The default relative tolerance is 0.10. This is a configurable geometry-screening heuristic. Choose it from the intended coordinate and the validity of the local fit before comparing rates with experiment. For tracked electronic states, pass the Boolean `tracking_passed` flag for each geometry.
4. Read each `EnergyModeAssessment`. A cut that passes these screens is fitted as a cubic–quartic residual to the known local harmonic potential. The assessment checks energies at the held-out points, solves for the one-dimensional levels on a bounded grid, and compares against the harmonic problem on the same domain. It checks numerical resolution and sensitivity to the grid boundaries. A mode that fails qualification contributes its harmonic energies.
5. Call `pyscf_esd.nonradiative_energy.run_energy_corrected_nonradiative` for each prepared channel. Pass the initial and final assessments separately. Read the harmonic and corrected rates, their numerical errors, and the per-mode application status in the result. Compute a lifetime for the included channels by summing their rates and the radiative rate, then taking the reciprocal.

For example, given a prepared IC channel `ic_channel` and assessments `ground_mode` and `excited_mode` for its final and initial surfaces respectively:

```python
from pyscf_esd.ic import ICBroadening
from pyscf_esd.nonradiative_energy import run_energy_corrected_nonradiative

result = run_energy_corrected_nonradiative(
    ic_channel,
    ICBroadening("gaussian", 25.0),
    initial_corrections=(excited_mode,),
    final_corrections=(ground_mode,),
)
```

Use `ISCBroadening` from `pyscf_esd.isc` for a prepared ISC channel. The Gaussian width is its standard deviation in cm⁻¹. The default includes finite-width contributions for either sign of the 0–0 gap, as in the prepared harmonic rates. Set `exclude_uphill=True` to close positive 0–0 gaps before broadening. Use `result.to_dict()` to retain the compared rates and diagnostics.

The energy correction adds the difference in the selected endpoint zero-point shifts to the available energy. On the accepting surface, a qualified fundamental replaces that mode's harmonic ladder spacing in the rate calculation. Higher quanta use multiples of that spacing. Every harmonic overlap, Duschinsky rotation and operator matrix element still enters the rate. The model estimates an energy sensitivity. Changes in vibrational wavefunctions, effects of coupling among anharmonic modes and changes in the electronic operators along the cut require a different model.

The geometry check measures distances in the supplied geometries and is invariant under rigid translations and rotations. It can flag when a large-amplitude Cartesian displacement along a nominal angular mode creates substantial bond stretching. A relaxed or curvilinear path changes both the potential and the kinetic problem. Supply samples and effective masses appropriate to the claimed one-dimensional coordinate. Geometry screening, electronic state tracking and fit checks answer different questions, and a reliable mode requires each of them.

## 5,6-Trimethylenecytosine benchmark

The retained gas-phase TDA/CAM-B3LYP/def2-TZVPP calculation follows the bright `S1` and two energetically accessible triplets by electronic character. It uses 54 modes, with IC, ISC to `T1` and `T2`, and radiative decay from the vibrational origin. The results below use a Gaussian standard deviation of 25 cm⁻¹. The original rate comparison predates the protected-bond screen. [Machine-readable evidence](benchmarks/tmcyt/nonradiative-cam-b3lyp.json)

- The harmonic rates were 4.93 × 10⁸ s⁻¹ for IC, 8.89 × 10⁸ s⁻¹ for ISC to `T1` and 5.59 × 10⁷ s⁻¹ for ISC to `T2`. The lifetime was 0.676 ns. The original energy correction increased IC by 19.9% and gave a lifetime of 0.622 ns. Sweeping the Gaussian standard deviation from 10 to 50 cm⁻¹ changed either lifetime by less than 0.03%.
- Holding the original correction to `S0` mode 2 harmonic reduced the IC increase to 0.56%. This amino-inversion-like Cartesian displacement lengthens an N–H bond from 1.001 Å at the center to 1.237–1.243 Å at ±2.5 harmonic RMS and 1.537–1.544 Å at ±4 RMS. The legacy fit's good agreement with inner held-out energies thus qualified the sampled cut, whose motion includes substantial N–H stretch. The protected-bond screen flags those archived points at its default tolerance when that N–H bond is declared. The ablation connects the distortion to a particular model sensitivity. A physical inversion rate contribution would also require an appropriate path and vibrational overlaps. [Experimental inversion and spectroscopy](https://doi.org/10.1063/1.4989465)
- A replay from the original prepared channels and sampled energies rejected the distorted mode on geometry alone. It gave corrected IC and summed ISC rates of 4.96 × 10⁸ and 9.76 × 10⁸ s⁻¹, respectively, and a lifetime of 0.661 ns. The two ISC channels and IC all passed the 0.5% numerical convergence criterion. The geometry screen improves the interpretation of the correction. The predicted lifetime still substantially underestimates the measured value.
- The measured lifetimes are 2.9 ± 0.2 ns and 3.2 ± 0.2 ns. The harmonic IC rate and the harmonic ISC rate to `T1` each exceed the full decay rate inferred from the first measurement, 3.45 × 10⁸ s⁻¹. This comparison uses the measured lifetime directly. Experimentally inferred IC and ISC rates also depend on how the ion signals and their relative cross sections are modeled. [2017 experiment](https://doi.org/10.1063/1.4989465) · [2020 supporting information, Table S2](https://ndownloader.figshare.com/files/22272204)
- The calculated `S1` origin, 36,377 cm⁻¹, exceeds the measured 31,510 cm⁻¹. The difference between the calculated vertical excitation and the published correlated vertical excitations is already about 4,500 cm⁻¹. Substituting the measured `S1` and `T1` origins with the native harmonic overlaps and electronic couplings raises IC by a factor of 4.1 and ISC to `T1` by a factor of 3.6. This diagnostic shows an electronic-energy error and leaves the roles of the couplings and local vibrational model unresolved. The native and origin-substitution calculations are recorded independently. [Published energy comparisons, Table II](https://doi.org/10.1063/1.4989465)

With access to the retained archive, replay the complete comparison from the repository root with the package installed.

```console
python examples/replay_tmcyt_energy_correction.py /path/to/TMCyt_Nonradiative_CAM_20261126
```

The evidence also includes the two-atom coordinate excerpt needed to reproduce the bond distortion independently of the archive. Run this excerpt from the repository root.

```python
import json
from math import dist
from pathlib import Path

path = Path("docs/benchmarks/tmcyt/nonradiative-cam-b3lyp.json")
geometry = json.loads(path.read_text(encoding="utf-8"))["s0_mode_2_bond_geometry"]
reference = geometry["reference_coordinates_bohr"]
displacement = geometry["displacement_at_positive_one_rms_bohr"]
reference_length = dist(*reference)
for radius in (1.0, 2.5, 4.0):
    points = [
        [center + radius * step for center, step in zip(atom, direction)]
        for atom, direction in zip(reference, displacement)
    ]
    change = dist(*points) / reference_length - 1
    print(f"{radius:g} RMS: N–H length change {change:.1%}")
```
