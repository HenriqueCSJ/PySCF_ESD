import math
import unittest

from pyscf_esd.antenna_experiment import (
    estimate_donor_transfer,
    estimate_metal_brightness,
    estimate_metal_decay,
    estimate_sensitization,
)


class ExperimentalEstimateTests(unittest.TestCase):
    def test_miyazaki_thf_donor_lifetimes(self):
        # DOI 10.1021/acs.jpclett.4c02417 p. 3. Treat the reported
        # uncertainties as independent standard uncertainties for this test.
        result = estimate_donor_transfer(65.4e-12, 1.2e-6, paired_sigma_s=0.2e-12,
                                         reference_sigma_s=0.01e-6)
        self.assertEqual(result.status, "positive_contrast")
        self.assertTrue(math.isclose(result.rate_s, 1.5289686544342506e10, rel_tol=1e-14))
        self.assertAlmostEqual(result.efficiency, 0.9999455, places=13)
        self.assertTrue(math.isclose(result.rate_sigma_s, 4.6760000141588405e7, rel_tol=1e-14))
        self.assertTrue(math.isclose(result.efficiency_sigma, 4.837821192322935e-7, rel_tol=1e-14))

    def test_correlated_donor_and_signed_unresolved_contrast(self):
        correlated = estimate_donor_transfer(
            1e-6, 2e-6, paired_sigma_s=1e-8, reference_sigma_s=4e-8, correlation=1,
        )
        self.assertAlmostEqual(correlated.rate_sigma_s, 0)
        self.assertAlmostEqual(correlated.efficiency_sigma, 0.005)
        unresolved = estimate_donor_transfer(2.0, 1.0, paired_sigma_s=0.1)
        self.assertEqual(unresolved.status, "unresolved")
        self.assertEqual(unresolved.contrast_rate_s, -0.5)
        self.assertEqual(unresolved.contrast_efficiency, -1.0)
        self.assertIsNone(unresolved.rate_s)
        self.assertIsNone(unresolved.efficiency)
        self.assertIsNone(unresolved.rate_sigma_s)
        self.assertEqual(unresolved.paired_sigma_s, 0.1)
        self.assertEqual(estimate_donor_transfer(1.0, 1.0).status, "unresolved")

    def test_single_level_metal_with_yield_or_radiative_lifetime(self):
        # Table 1 arithmetic check for the Eu complex in THF. The authors
        # estimate the intrinsic yield using a magnetic-dipole reference.
        eu = estimate_metal_decay(0.80e-3, intrinsic_quantum_yield=0.64)
        self.assertEqual(eu.method, "intrinsic_quantum_yield")
        self.assertAlmostEqual(eu.radiative_rate_s, 800.0)
        self.assertAlmostEqual(eu.nonradiative_rate_s, 450.0)

        result = estimate_metal_decay(
            2.0, intrinsic_quantum_yield=0.4, lifetime_sigma_s=0.1,
            intrinsic_quantum_yield_sigma=0.02, correlation=0.5,
        )
        self.assertAlmostEqual(result.total_rate_sigma_s, 0.025)
        self.assertAlmostEqual(result.radiative_rate_sigma_s, 0.01)
        self.assertAlmostEqual(result.nonradiative_rate_sigma_s, math.sqrt(0.000475))
        alternate = estimate_metal_decay(
            2.0, radiative_lifetime_s=4.0, lifetime_sigma_s=0.1,
            radiative_lifetime_sigma_s=0.2, correlation=1.0,
        )
        self.assertEqual(alternate.method, "radiative_lifetime")
        self.assertEqual(alternate.radiative_rate_s, 0.25)
        self.assertEqual(alternate.nonradiative_rate_s, 0.25)
        self.assertEqual(alternate.intrinsic_quantum_yield, 0.5)
        self.assertAlmostEqual(alternate.intrinsic_quantum_yield_sigma, 0.0)
        self.assertAlmostEqual(alternate.nonradiative_rate_sigma_s, 0.0125)

    def test_sensitization_retains_signed_and_above_unity_ratios(self):
        physical = estimate_sensitization(0.4, 0.8, ligand_excited_sigma=0.02,
                                          directly_excited_sigma=0.04, correlation=1)
        self.assertEqual(physical.status, "physical_ratio")
        self.assertEqual(physical.efficiency, 0.5)
        self.assertAlmostEqual(physical.efficiency_sigma, 0)
        for value, expected in ((0.75, 1.5), (-0.1, -0.2)):
            with self.subTest(ligand_yield=value):
                apparent = estimate_sensitization(value, 0.5)
                self.assertEqual(apparent.status, "apparent_ratio")
                self.assertEqual(apparent.apparent_efficiency, expected)
                self.assertIsNone(apparent.efficiency)

    def test_akl_eul3_measured_brightness_and_covariance(self):
        # DOI 10.1002/ejic.202300785, Tables 1 and 2. One-photon excitation in MeOH.
        result = estimate_metal_brightness(330, 57000, 0.44)
        self.assertEqual(result.wavelength_nm, 330)
        self.assertEqual(result.brightness_l_mol_inverse_cm_inverse, 25080)
        self.assertIsNone(result.brightness_sigma_l_mol_inverse_cm_inverse)
        # These standard uncertainties are synthetic and test propagation only.
        correlated = estimate_metal_brightness(
            330, 57000, 0.44, molar_absorptivity_sigma_l_mol_inverse_cm_inverse=1000,
            metal_quantum_yield_sigma=0.01, correlation=0.5,
        )
        expected = math.sqrt(440**2 + 570**2 + 440 * 570)
        self.assertAlmostEqual(correlated.brightness_sigma_l_mol_inverse_cm_inverse, expected)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "both input standard uncertainties"):
            estimate_donor_transfer(1, 2, paired_sigma_s=0.1, correlation=0.2)
        with self.assertRaisesRegex(ValueError, "positive"):
            estimate_donor_transfer(0, 2)
        with self.assertRaisesRegex(ValueError, "either"):
            estimate_metal_decay(1, intrinsic_quantum_yield=0.4, radiative_lifetime_s=2)
        with self.assertRaisesRegex(ValueError, "shorter"):
            estimate_metal_decay(2, radiative_lifetime_s=1)
        with self.assertRaisesRegex(ValueError, "fraction"):
            estimate_metal_decay(1, intrinsic_quantum_yield=1.2)
        with self.assertRaisesRegex(ValueError, "positive"):
            estimate_sensitization(0.1, 0)
        with self.assertRaisesRegex(ValueError, "fraction"):
            estimate_metal_brightness(330, 57000, 44)
