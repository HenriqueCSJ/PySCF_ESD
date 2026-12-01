"""Contract and optional CUDA finite-difference checks for signed IC couplings."""

from contextlib import nullcontext
from dataclasses import replace
from os import environ
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pyscf_esd.cpu import ElectronicConvergenceError, Settings
from pyscf_esd.gpu import GpuElectronicPoint, _native_tda_coupling, solve_point


class GpuICAdapterTests(unittest.TestCase):
    def setUp(self):
        self.mol = SimpleNamespace(natm=2, spin=0, has_ecp=lambda: False, pseudo=None)
        self.mf = SimpleNamespace(mo_coeff=SimpleNamespace(device=nullcontext()), converged=True)
        self.td = SimpleNamespace(_scf=self.mf, mol=self.mol, singlet=True)
        self.point = GpuElectronicPoint(
            mol=self.mol, settings=Settings("6-31g*", "pbe0", nstates=3), mo_coeff=np.eye(5), nocc=1,
            amplitudes=np.zeros((3, 1, 4)), excitation_energies_hartree=np.array([0.2, 0.4, 0.5]),
            transition_dipoles_au=np.zeros((3, 3)), ground_energy_hartree=-1.,
            scf_residual=0., tda_residuals=np.zeros(3), attempts=(), _mean_field=self.mf, _tda=self.td,
        )

    def test_propagates_root_phase_and_cartesian_convention(self):
        with (
            patch("pyscf_esd.gpu._validate_native_ic_root") as validate,
            patch.object(GpuElectronicPoint, "reference_stability", return_value=(True, True)),
            patch("pyscf_esd.gpu._native_tda_coupling") as native,
        ):
            native.return_value = np.array([[0.11, -0.21, 0.31], [0.42, 0.52, -0.62]])
            result = self.point.cartesian_derivative_coupling(1, phase=-1, electron_translation=True)
            validate.assert_called_once_with(self.td, self.point, 1)
            native.assert_called_once_with(self.td, 1, self.point.settings, electron_translation=True)
            np.testing.assert_array_equal(result, -native.return_value)
            self.assertFalse(result.flags.writeable)

    def test_rejects_unqualified_roots_and_references(self):
        for index, error in (
            (True, "zero-based integer"), (3, "request the target"), (2, "higher reference root"),
        ):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, error):
                self.point.cartesian_derivative_coupling(index)
        with self.assertRaisesRegex(ValueError, "phase"):
            self.point.cartesian_derivative_coupling(0, phase=True)
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            self.point.cartesian_derivative_coupling(0, electron_translation=1)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            self.point.cartesian_derivative_coupling(0, minimum_gap_hartree=np.nan)
        with self.assertRaisesRegex(ElectronicConvergenceError, "isolated NAC"):
            replace(
                self.point, excitation_energies_hartree=np.array([0.2, 0.20001, 0.5]),
            ).cartesian_derivative_coupling(0)
        with self.assertRaisesRegex(ElectronicConvergenceError, "RKS reference fails"):
            replace(self.point, scf_residual=1.).cartesian_derivative_coupling(0)
        self.mf.with_solvent = object()
        with self.assertRaisesRegex(ValueError, "gas-phase"):
            self.point.cartesian_derivative_coupling(0)

    def test_native_dispatch_uses_scaled_outputs_for_one_based_state(self):
        tda = SimpleNamespace(mol=self.mol, e=self.point.excitation_energies_hartree)
        raw = np.arange(6, dtype=float).reshape(2, 3)
        etf = -raw.copy()
        energy = tda.e[1]
        nac = SimpleNamespace(
            kernel=Mock(), de=energy * raw, de_scaled=raw, de_etf=energy * etf, de_etf_scaled=etf,
        )
        tda.NAC = Mock(return_value=nac)
        settings = replace(self.point.settings, cphf_max_cycle=37, cphf_conv_tol=2e-8)
        with patch("pyscf_esd.gpu._check_native_ic_response") as check:
            for electron_translation, expected in ((False, raw), (True, etf)):
                with self.subTest(electron_translation=electron_translation):
                    result = _native_tda_coupling(tda, 1, settings, electron_translation=electron_translation)
                    np.testing.assert_array_equal(result, expected)
            self.assertEqual(tda.NAC.call_count, 2)
            nac.kernel.assert_called_with(states=(0, 2))
            self.assertEqual(nac.cphf_max_cycle, 37)
            self.assertEqual(nac.cphf_conv_tol, 2e-8)
            self.assertFalse(nac.ris_zvector_solver)
            check.assert_called_with(nac, 1, energy)
            nac.de_scaled = nac.de
            with self.assertRaisesRegex(ElectronicConvergenceError, "vertical gap"):
                _native_tda_coupling(tda, 1, settings, electron_translation=False)
            nac.de_etf_scaled = np.full((2, 3), np.nan)
            with self.assertRaisesRegex(ElectronicConvergenceError, "nonfinite"):
                _native_tda_coupling(tda, 1, settings, electron_translation=True)


@unittest.skipUnless(environ.get("PYSCF_ESD_TEST_GPU_IC") == "1", "requires a configured CUDA GPU4PySCF stack")
class GpuICFiniteDifferenceTests(unittest.TestCase):
    def test_df_water_signed_overlap_and_etf(self):
        self._check_water_signed_overlap_and_etf(density_fitting=True)

    def test_direct_water_signed_overlap_and_etf(self):
        self._check_water_signed_overlap_and_etf(density_fitting=False)

    def _check_water_signed_overlap_and_etf(self, *, density_fitting):
        from pyscf import gto

        symbols = ("O", "H", "H")
        coordinates = np.array([[0., 0., 0.], [1.45, 0., 1.1], [-1.65, 0., 1.08]])
        settings = Settings("6-31g*", "pbe0", nstates=5, grid_level=3, cphf_conv_tol=1e-8)
        point = solve_point(symbols, coordinates, settings, density_fitting=density_fitting)
        masses = point.mol.atom_mass_list(isotope_avg=True)
        center = coordinates - np.average(coordinates, axis=0, weights=masses)
        sqrt_mass = np.sqrt(masses[:, None])
        translations = np.broadcast_to(np.eye(3)[:, None, :], (3, 3, 3))
        rotations = np.cross(np.eye(3)[:, None, :], center)
        rigid, _ = np.linalg.qr((np.concatenate((translations, rotations)) * sqrt_mass).reshape(6, -1).T)
        direction = np.zeros_like(coordinates)
        direction[1] = coordinates[1]
        weighted = (direction * sqrt_mass).ravel()
        direction = (weighted - rigid @ (rigid.T @ weighted)).reshape(coordinates.shape) / sqrt_mass
        direction /= np.linalg.norm(direction)
        root = 2

        def phase_aligned_overlap(displaced, cross):
            mo = point.mo_coeff.T @ cross @ displaced.mo_coeff
            nocc = point.nocc
            occupied = mo[:nocc, :nocc]
            virtual = mo[nocc:, nocc:]
            x_trial = displaced.amplitudes[root]
            phase_overlap = np.einsum("ia,jb,ij,ab->", point.amplitudes[root], x_trial, occupied, virtual)
            self.assertGreater(abs(phase_overlap), 0.49)
            # Replacing occupied column i by virtual column a changes its
            # determinant by (S_oo^-1 S_ov)[i,a]. Both spin determinants are used.
            ratios = np.linalg.solve(occupied, mo[:nocc, nocc:])
            return 2 * np.linalg.det(occupied)**2 * np.sum(x_trial * ratios) * np.sign(phase_overlap)

        def finite_difference(step):
            displaced = [
                solve_point(symbols, coordinates + sign * step * direction, settings, density_fitting=density_fitting)
                for sign in (-1, 1)
            ]
            cross = [gto.intor_cross("int1e_ovlp", point.mol, other.mol) for other in displaced]
            overlaps = [phase_aligned_overlap(other, overlap) for other, overlap in zip(displaced, cross)]
            derivative = (overlaps[1] - overlaps[0]) / (2 * step)
            return derivative, (cross[1] - cross[0]) / (2 * step)

        fd_coarse, _ = finite_difference(1e-3)
        fd, cross_derivative = finite_difference(5e-4)
        raw = point.cartesian_derivative_coupling(root)
        etf = point.cartesian_derivative_coupling(root, electron_translation=True)
        nocc = point.nocc
        transition = point.mo_coeff[:, :nocc] @ point.amplitudes[root] @ point.mo_coeff[:, nocc:].T
        correction = np.sum(cross_derivative * (transition - transition.T))
        self.assertGreater(abs(fd), 1e-3)
        self.assertAlmostEqual(fd, fd_coarse, delta=2e-6)
        self.assertAlmostEqual(np.sum(raw * direction), fd, delta=2e-5)
        self.assertAlmostEqual(np.sum(etf * direction), fd - correction, delta=2e-5)
        np.testing.assert_allclose(etf.sum(axis=0), 0., atol=2e-5)
