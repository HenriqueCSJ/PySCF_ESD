import math
import unittest

from pyscf_esd.antenna_emission import EmissionLine


class EmissionLineTests(unittest.TestCase):
    def test_vacuum_einstein_a_matches_nist_strength_conventions(self):
        wavelength_angstrom = 6000.0
        line = EmissionLine(
            "upper", "lower", 1e8 / wavelength_angstrom,
            electric_strength_ea0_squared=1.0, magnetic_strength_mu_b_squared=1.0,
        )
        # NIST Spectral Lines, Eq. (20) for E1 and the conversions table for M1.
        self.assertTrue(math.isclose(line.vacuum_electric_rate_s, 2.0261e18 / wavelength_angstrom**3,
                                     rel_tol=3e-5))
        self.assertTrue(math.isclose(line.vacuum_magnetic_rate_s, 2.6974e13 / wavelength_angstrom**3,
                                     rel_tol=3e-5))
        self.assertEqual(line.rate_s, line.vacuum_rate_s)
        self.assertTrue(math.isclose(line.photon_energy_joule, 6.62607015e-34 * 299792458 / 600e-9,
                                     rel_tol=1e-11))

    def test_complex_moments_medium_factors_and_explicit_upper_state_average(self):
        moments = EmissionLine.from_moments(
            "D0", "F1", 17000.0, photon_band="red",
            electric_moment_ea0=(3 + 4j, 2j, 0), magnetic_moment_mu_b=(1j, 0, 2),
            electric_medium_factor=2.0, magnetic_medium_factor=3.0,
        )
        self.assertEqual(moments.electric_strength_ea0_squared, 29.0)
        self.assertEqual(moments.magnetic_strength_mu_b_squared, 5.0)
        self.assertEqual(moments.upper_degeneracy, 1)
        self.assertAlmostEqual(moments.rate_s,
                               2 * moments.vacuum_electric_rate_s + 3 * moments.vacuum_magnetic_rate_s)
        multiplet = EmissionLine(
            "D0", "F1", 17000.0, electric_strength_ea0_squared=87.0,
            magnetic_strength_mu_b_squared=15.0, upper_degeneracy=3,
        )
        self.assertEqual(multiplet.vacuum_rate_s, moments.vacuum_rate_s)

        md_only = EmissionLine("D0", None, 17000.0, magnetic_strength_mu_b_squared=1.0)
        zero_ed = EmissionLine("D0", None, 17000.0, electric_strength_ea0_squared=0.0)
        self.assertIsNone(md_only.vacuum_electric_rate_s)
        self.assertEqual(md_only.rate_s, md_only.vacuum_magnetic_rate_s)
        self.assertEqual(zero_ed.vacuum_electric_rate_s, 0.0)

    def test_measured_rate_passes_through_and_ambiguous_inputs_are_rejected(self):
        line = EmissionLine("D0", None, 16000, measured_rate_s=0.0)
        self.assertEqual(line.rate_s, 0.0)
        self.assertIsNone(line.vacuum_rate_s)
        self.assertIsNone(line.vacuum_electric_rate_s)
        self.assertIsNone(line.vacuum_magnetic_rate_s)
        with self.assertRaisesRegex(ValueError, "combined"):
            EmissionLine("D0", "F2", 16000, measured_rate_s=80, electric_strength_ea0_squared=0)
        with self.assertRaisesRegex(ValueError, "already includes"):
            EmissionLine("D0", "F2", 16000, measured_rate_s=80, magnetic_medium_factor=2)
        with self.assertRaisesRegex(ValueError, "positive"):
            EmissionLine("D0", "F2", 0, measured_rate_s=80)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            EmissionLine("D0", "F2", 16000, upper_degeneracy=1.5, magnetic_strength_mu_b_squared=1)
        with self.assertRaisesRegex(ValueError, "Cartesian"):
            EmissionLine.from_moments("D0", "F2", 16000, electric_moment_ea0=(1, 0))
        with self.assertRaisesRegex(ValueError, "finite"):
            EmissionLine.from_moments("D0", "F2", 16000, magnetic_moment_mu_b=(float("nan"), 0, 0))
        with self.assertRaisesRegex(ValueError, "measured rate or"):
            EmissionLine("D0", "F2", 16000)
