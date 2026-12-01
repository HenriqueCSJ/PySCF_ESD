"""Independent determinant-overlap and weak-coupling checks for the native rates."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pyscf_esd import (
    ICBroadening, ISCBroadening, analytic_tda_ground_triplet_soc, analytic_tda_pair_derivative_coupling,
    assemble_pyscf_tda_soc, load_ic_channel, load_isc_channel, phase_matched_coupling_slopes,
    prepare_ic_channel, prepare_reverse_isc_channel, prepare_tda_ic_channel, run_prepared_ic,
    run_prepared_isc, save_ic_channel, save_isc_channel,
)
from pyscf_esd.determinant_overlap import determinant_expansion_overlap


def _singles(td, root):
    x = td.xy[root][0]
    nocc, nvir = x.shape
    ground = np.tile(np.arange(nocc), (x.size, 1))
    holes, particles = np.indices(x.shape).reshape(2, -1)
    excited = ground.copy()
    excited[np.arange(x.size), holes] = nocc + particles
    spin_sign = 1 if td.singlet else -1
    return np.r_[x.ravel(), spin_sign * x.ravel()], np.vstack([excited, ground]), np.vstack([ground, excited])


def _overlap(bra, bra_root, ket, ket_root, mo_overlap):
    q, q_alpha, q_beta = _singles(bra, bra_root)
    p, p_alpha, p_beta = _singles(ket, ket_root)
    return determinant_expansion_overlap(q, p, q_alpha, q_beta, p_alpha, p_beta, mo_overlap)


class CouplingSampleTests(unittest.TestCase):
    def test_independent_phases_complex_slopes_and_step_refinement(self):
        phases = np.array([[[-1, 1], [1, 1]], [[1, -1], [-1, -1]]])
        values = np.array([2j, -1 + 1j, 3])
        slopes = np.array([[1j, 2j, 3], [-1 - 1j, 0, -3j]])
        step = 0.001
        coarse = (values + step * np.array([-1, 1])[None, :, None] * slopes[:, None])
        fine = (values + step / 2 * np.array([-1, 1])[None, :, None] * slopes[:, None])
        signed_coarse = coarse * np.prod(phases, axis=-1)[..., None]
        result = phase_matched_coupling_slopes(
            signed_coarse, fine, coarse_step=step, coarse_state_overlaps=0.99 * phases,
            fine_state_overlaps=np.ones_like(phases),
        )
        np.testing.assert_allclose(result.derivatives, slopes, atol=2e-12)
        np.testing.assert_allclose(result.step_halving_change, 0, atol=2e-12)
        with self.assertRaisesRegex(ValueError, "qualified signed overlap"):
            phase_matched_coupling_slopes(
                signed_coarse, fine, coarse_step=step, coarse_state_overlaps=0.2 * phases,
                fine_state_overlaps=np.ones_like(phases),
            )
        with self.assertRaisesRegex(ValueError, "step-halving"):
            phase_matched_coupling_slopes(
                signed_coarse, fine * 2, coarse_step=step, coarse_state_overlaps=0.99 * phases,
                fine_state_overlaps=np.ones_like(phases),
            )


@unittest.skipUnless(find_spec("pyscf"), "PySCF is required")
class NativeNonradiativeTests(unittest.TestCase):
    coordinates = np.array([[0., 0., 0.], [1.45, 0., 1.10], [-1.65, 0., 1.08]])
    direction = np.array([[0., 0.2, -0.1], [0.25, 0., 0.3], [-0.3, -0.2, 0.2]])
    direction /= np.linalg.norm(direction)

    @staticmethod
    def _at(coordinates):
        from pyscf import dft, gto

        mol = gto.M(atom=list(zip(("O", "H", "H"), coordinates)), basis="sto-3g", unit="Bohr", verbose=0)
        mf = dft.RKS(mol, xc="b3lyp")
        mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
        mf.small_rho_cutoff = 0
        mf.grids.level = 1
        mf.kernel()
        if not mf.converged:
            raise AssertionError("the test RKS did not converge")
        tda = []
        for spin in (True, False):
            td = mf.TDA()
            td.singlet = spin
            td.conv_tol, td.lindep = 1e-11, 1e-25
            nocc = np.count_nonzero(mf.mo_occ == 2)
            nvir = len(mf.mo_occ) - nocc
            # Dense diagonalization of the ten-dimensional native operator
            # keeps this oracle independent of Davidson root selection.
            action, _ = td.gen_vind()
            operator = action(np.eye(nocc * nvir))
            energies, vectors = np.linalg.eigh(operator)
            amplitudes = vectors.T[:4] / np.sqrt(2)
            td.e = energies[:4]
            td.converged = np.linalg.norm(action(amplitudes) - td.e[:, None] * amplitudes, axis=1) < 1e-11
            td.xy = [(amplitude.reshape(nocc, nvir), 0) for amplitude in amplitudes]
            tda.append(td)
        return tuple(tda)

    def test_analytic_pair_signed_overlap_and_reverse_for_both_spins(self):
        from pyscf import gto, lib

        with lib.with_omp_threads(1):
            bra = self._at(self.coordinates)
            displaced = {
                (step, sign): self._at(self.coordinates + sign * step * self.direction)
                for step in (1e-3, 5e-4) for sign in (-1, 1)
            }
            for i, td in enumerate(bra):
                final_root, initial_root = 0, 2
                with self.subTest(singlet=td.singlet):
                    analytic = analytic_tda_pair_derivative_coupling(td, final_root, initial_root)
                    reverse = analytic_tda_pair_derivative_coupling(td, initial_root, final_root)
                    both_flipped = analytic_tda_pair_derivative_coupling(
                        td, final_root, initial_root, final_phase=-1, initial_phase=-1,
                    )
                    flipped = analytic_tda_pair_derivative_coupling(td, final_root, initial_root, final_phase=-1)
                    np.testing.assert_allclose(analytic.cartesian_per_bohr, -reverse.cartesian_per_bohr, atol=1e-10)
                    np.testing.assert_allclose(analytic.cartesian_per_bohr, both_flipped.cartesian_per_bohr, atol=1e-10)
                    np.testing.assert_allclose(analytic.cartesian_per_bohr, -flipped.cartesian_per_bohr, atol=1e-10)
                    differences = []
                    for step in (1e-3, 5e-4):
                        cross_overlap = []
                        for sign in (-1, 1):
                            ket = displaced[(step, sign)][i]
                            mo = td._scf.mo_coeff.T @ gto.intor_cross("int1e_ovlp", td.mol, ket.mol) @ ket._scf.mo_coeff
                            track = _overlap(td, initial_root, ket, initial_root, mo)
                            self.assertGreater(abs(track), 0.99)
                            cross_overlap.append(np.sign(track) * _overlap(td, final_root, ket, initial_root, mo))
                        differences.append((cross_overlap[1] - cross_overlap[0]) / (2 * step))
                    expected = float(np.vdot(analytic.cartesian_per_bohr, self.direction))
                    self.assertGreater(abs(expected), 1e-3)
                    np.testing.assert_allclose(differences, expected, atol=1e-6, rtol=2e-5)
                    with self.assertRaisesRegex(ValueError, "higher TDA root"):
                        analytic_tda_pair_derivative_coupling(td, 0, 3)

    def test_native_isc_bare_soc_and_slopes_and_prepared_replay(self):
        from pyscf import gto, lib
        from pyscf.data.nist import AMU2AU

        with lib.with_omp_threads(1), TemporaryDirectory() as temporary:
            st, tt = self._at(self.coordinates)
            # Retained roots are deliberately reordered.
            retained = assemble_pyscf_tda_soc(st, tt, singlet_roots=(1,), triplet_roots=(2, 0))
            known = retained.spin_orbit_hartree[0, 5:8]
            selected = retained.reverse_isc_soc(0)
            np.testing.assert_array_equal(selected.soc_hartree, known)
            np.testing.assert_array_equal(retained.reverse_isc_soc(0, triplet_phase=-1).soc_hartree, -known)
            analytic = analytic_tda_ground_triplet_soc(tt)
            self.assertGreater(np.linalg.norm(known), 1e-8)
            np.testing.assert_allclose(analytic.soc_hartree, known, atol=2e-15, rtol=1e-10)
            slopes, overlaps = [], []
            for step in (1e-3, 5e-4):
                sampled, tracked = [], []
                for sign in (-1, 1):
                    ss, ts = self._at(self.coordinates + sign * step * self.direction)
                    mo = tt._scf.mo_coeff.T @ gto.intor_cross("int1e_ovlp", tt.mol, ts.mol) @ ts._scf.mo_coeff
                    nocc = np.count_nonzero(tt._scf.mo_occ == 2)
                    tracked.append((np.linalg.det(mo[:nocc, :nocc])**2, _overlap(tt, 0, ts, 0, mo)))
                    sampled.append(assemble_pyscf_tda_soc(ss, ts, singlet_roots=(0,), triplet_roots=(0,))
                                   .reverse_isc_soc().soc_hartree)
                slopes.append(np.array([sampled]))
                overlaps.append(np.array([tracked]))
            finite = phase_matched_coupling_slopes(
                *slopes, coarse_step=1e-3, coarse_state_overlaps=overlaps[0], fine_state_overlaps=overlaps[1],
            )
            expected = np.einsum("ax,axs->s", self.direction, analytic.cartesian_derivatives_hartree_per_bohr)
            self.assertGreater(np.linalg.norm(expected), 1e-8)
            np.testing.assert_allclose(finite.derivatives[0], expected, atol=2e-10, rtol=2e-5)

            mol = tt.mol
            masses = np.repeat(mol.atom_mass_list(isotope_avg=True) * AMU2AU, 3)
            hessian = np.diag(masses * 0.008**2).reshape(3, 3, 3, 3).transpose(0, 2, 1, 3)
            surfaces = dict(initial_energy_hartree=-74.99, final_energy_hartree=-75.,
                            initial_gradient=np.zeros((3, 3)), final_gradient=np.zeros((3, 3)))
            weights = np.array([0.2, 0.3, 0.5])
            channel = prepare_reverse_isc_channel(mol, mol, hessian, hessian, spin_weights=weights,
                                                  coupling=analytic, **surfaces)
            np.testing.assert_array_equal(channel.soc_hartree, analytic.soc_hartree)
            self.assertEqual((channel.initial_state, channel.final_state), ("T1", "S0"))
            renamed = prepare_reverse_isc_channel(
                mol, mol, hessian, hessian, coupling=analytic, spin_weights=weights,
                initial_state="T7", final_state="Ground singlet", **surfaces,
            )
            self.assertEqual((renamed.initial_state, renamed.final_state), ("T7", "Ground singlet"))
            for initial_state, final_state, message in (
                ("T1", "s02", "canonical final state S0"), ("S1", "T1", "canonical initial state"),
                ("T0", "Ground singlet", "canonical initial state"),
                ("Emitting triplet", "T1", "canonical final state"),
            ):
                with self.subTest(initial_state=initial_state, final_state=final_state), self.assertRaisesRegex(ValueError, message):
                    prepare_reverse_isc_channel(
                        mol, mol, hessian, hessian, coupling=analytic, spin_weights=weights,
                        initial_state=initial_state, final_state=final_state, **surfaces,
                    )
            self.assertEqual(channel.soc_derivatives.shape, (3, 3))
            path = Path(temporary) / "reverse.npz"
            save_isc_channel(path, channel)
            replayed = load_isc_channel(path)
            self.assertEqual(replayed.spin_preparation, "initial_triplet")
            np.testing.assert_array_equal(replayed.soc_derivatives, channel.soc_derivatives)
            result = run_prepared_isc(replayed, broadening=ISCBroadening("gaussian", 500))
            self.assertTrue(result.converged)
            self.assertGreater(result.total_rate_s_inverse, 0)
            self.assertAlmostEqual(result.total_rate_s_inverse / (weights @ result.rate_s_inverse), 1)
            rate_factor = 2 * np.pi * 219474.6313632 / 2.4188843265864e-17
            kernel = result.broadening.density_per_cm_inverse
            expected = rate_factor * (weights @ abs(known)**2) * kernel(channel.gap_00_hartree * 219474.6313632)
            self.assertAlmostEqual((weights @ result.constant_rate_s_inverse) / expected, 1, places=7)

            nac = analytic_tda_pair_derivative_coupling(tt, 0, 2)
            ic = prepare_tda_ic_channel(mol, mol, hessian, hessian, coupling=nac, **surfaces)
            projected = prepare_ic_channel(mol, mol, hessian, hessian, **surfaces,
                                           cartesian_derivative_couplings_per_bohr=nac.cartesian_per_bohr)
            np.testing.assert_array_equal(ic.derivative_couplings_au, projected.derivative_couplings_au)
            self.assertEqual((ic.initial_state, ic.final_state), ("T3", "T1"))
            renamed = prepare_tda_ic_channel(
                mol, mol, hessian, hessian, coupling=nac,
                initial_state="T9", final_state="Lower triplet", **surfaces,
            )
            self.assertEqual((renamed.initial_state, renamed.final_state), ("T9", "Lower triplet"))
            for initial_state, final_state, message in (
                ("T3", "S1", "excited T states"), ("T0", "Lower triplet", "excited T states"),
                ("Upper triplet", "S0", "excited T states"), ("T1", "t01", "distinct states"),
            ):
                with self.subTest(initial_state=initial_state, final_state=final_state), self.assertRaisesRegex(ValueError, message):
                    prepare_tda_ic_channel(
                        mol, mol, hessian, hessian, coupling=nac,
                        initial_state=initial_state, final_state=final_state, **surfaces,
                    )
            path = Path(temporary) / "pair.npz"
            save_ic_channel(path, ic)
            result = run_prepared_ic(load_ic_channel(path), broadening=ICBroadening("gaussian", 500))
            self.assertTrue(result.converged)
            self.assertGreater(result.rate_s_inverse, 0)
            moved = mol.set_geom_(self.coordinates + 0.1, unit="Bohr", inplace=False)
            for adapter, kwargs in ((prepare_tda_ic_channel, {"coupling": nac}),
                                    (prepare_reverse_isc_channel, {"coupling": analytic, "spin_weights": weights})):
                with self.assertRaisesRegex(ValueError, "Cartesian frame"):
                    adapter(moved, mol, hessian, hessian, **kwargs, **surfaces)
