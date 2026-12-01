"""Focused checks of the prepared IC/ISC mode-selection protocol."""

from importlib.util import find_spec
import unittest

import numpy as np

from pyscf_esd import (
    ICBroadening, ICChannel, ICPreparation, ISCBroadening, ISCChannel,
    run_nonradiative, run_prepared_ic, select_nonradiative_modes,
)


class NonradiativeProtocolTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("scipy"), "SciPy is required for the hybrid solver")
    def test_weighted_isc_hybrid_keeps_offset_and_displaced_spectator(self):
        channel = ISCChannel(
            [.010, .012], [.010, .012], electronic_gap_hartree=-.010,
            soc_hartree=[2e-5j, 1e-5, 3e-5j],
            soc_derivatives=[[3e-6j, -2e-6j, 4e-6], [0, 0, 0]],
            shift_au=[1.0, 3.5], expansion_origin="final",
            spin_preparation="initial_triplet", initial_state="T1", final_state="S0",
            spin_weights=[.2, .5, .3],
        )
        result = run_nonradiative(
            channel, broadening=ISCBroadening("gaussian", 300), initial_residual={(4, 0): 1e-7},
        )
        self.assertEqual(result.preferred_model, "hybrid", result.diagnostics)
        self.assertEqual(result.selection.active_modes, (0,))
        self.assertEqual(result.selection.spectator_modes, (1,))
        self.assertTrue(result.diagnostics["harmonic_partition"]["passed"])
        self.assertTrue(result.diagnostics["hybrid_numerics"]["passed"])
        self.assertGreater(result.hybrid.time_points, 0)
        self.assertNotAlmostEqual(result.hybrid_rate_s_inverse / result.baseline.total_rate_s_inverse, 1)
        self.assertEqual(result.rate_s_inverse, channel.spin_weights @ result.hybrid.rate_s_inverse[-1])
        np.testing.assert_allclose(result.hybrid.rate_s_inverse[:3].sum(axis=0),
                                   result.hybrid.rate_s_inverse[-1], rtol=1e-12)

    def test_explicit_harmonic_fallbacks(self):
        channel = ICChannel(
            [.010], [.010], electronic_gap_hartree=-.010, derivative_couplings_au=[1e-3],
        )
        broadening = ICBroadening("lorentzian", 300)
        run_options = (
            ("anharmonicity_unassessed", dict(broadening=broadening)),
            ("hybrid_requires_gaussian_broadening", dict(broadening=broadening, final_residual={(4,): 1e-7})),
            ("hybrid_requires_boltzmann_preparation",
             dict(broadening=ICBroadening("gaussian", 300), final_residual={(4,): 1e-7},
                  preparation=ICPreparation(initial_quanta=[1]))),
        )
        for reason, options in run_options:
            with self.subTest(reason=reason):
                result = run_nonradiative(channel, **options)
                self.assertEqual(result.diagnostics["reason"], reason)
                self.assertEqual(result.preferred_model, "harmonic")
                self.assertIsNone(result.hybrid)
                self.assertEqual(result.rate_s_inverse, result.baseline.rate_s_inverse)
                self.assertEqual(result.rate_s_inverse, run_prepared_ic(
                    channel, broadening=options["broadening"],
                    preparation=options.get("preparation", ICPreparation()),
                ).rate_s_inverse)

    @unittest.skipUnless(find_spec("scipy"), "SciPy is required for the hybrid solver")
    def test_low_integrated_strength_can_dominate_at_resonance(self):
        channel = ICChannel(
            [.010, .017], [.010, .017], electronic_gap_hartree=-.017,
            derivative_couplings_au=[1e-3, 5e-5],
        )
        result = run_nonradiative(
            channel, broadening=ICBroadening("gaussian", 160), initial_residual={(4, 0): 1e-7},
        )
        self.assertEqual(result.selection.active_modes, (0,))
        self.assertGreater(result.selection.diagnostics["weighted_operator_coverage"], .99)
        self.assertGreater(result.rate_s_inverse, 0)
        self.assertEqual(result.diagnostics["reason"], "harmonic_partition_rate_mismatch")
        self.assertFalse(result.diagnostics["harmonic_partition"]["passed"])
        self.assertIsNone(result.hybrid)

    def test_mixed_residual_keeps_its_full_support(self):
        frequencies = [.010, .011, .012, .013]
        channel = ICChannel(
            frequencies, frequencies, electronic_gap_hartree=-.010,
            derivative_couplings_au=[0, 0, 0, 1e-3],
        )
        result = select_nonradiative_modes(
            channel, initial_residual={(4, 0, 0, 0): 1e-7}, final_residual={(0, 2, 2, 0): 2e-7},
        )
        self.assertEqual(result.diagnostics["anharmonic_seed_modes"], [0, 1, 2])
        self.assertEqual(result.diagnostics["promoting_modes_added"], [3])
        self.assertEqual(result.active_modes, (0, 1, 2, 3))
        self.assertTrue(result.eligible)


if __name__ == "__main__":
    unittest.main()
