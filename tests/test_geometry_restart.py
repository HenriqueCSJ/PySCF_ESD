"""Geometry optimizer, restart and electronic-path regression tests."""

from collections import OrderedDict
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pyscf_esd.cpu import ElectronicConvergenceError, Settings
from pyscf_esd.electronic_workflow import (
    _ElectronicSession, _GroundPoint, _TrackedPoint, _atomic_hessian, _find_minima, _prepare_ground, optimize_ground,
)
from pyscf_esd.geometry_optimization import optimize_geometric, select_optimizer
from pyscf_esd.state_tracking import StateTrackingError, track_state


class GeometrySelectionTests(unittest.TestCase):
    def test_auto_limits_internal_coordinates_to_nonlinear_polyatomic_input(self):
        cube = np.array([[a, b, c] for a in (-1., 1.) for b in (-1., 1.) for c in (-1., 1.)])
        self.assertEqual(select_optimizer("auto", cube, available=True), ("geometric", "nonlinear_polyatomic_input"))
        self.assertEqual(select_optimizer("auto", cube, available=False), ("cartesian", "geometric_unavailable"))
        self.assertEqual(select_optimizer("auto", cube[:7]), ("cartesian", "fewer_than_eight_atoms"))
        cube[:, 1:] = 0
        self.assertEqual(select_optimizer("auto", cube, available=True), ("cartesian", "linear_or_nearly_linear_input"))
        with self.assertRaisesRegex(ValueError, "optional geometric package"):
            select_optimizer("geometric", cube, available=False)


@unittest.skipUnless(find_spec("pyscf") is not None, "requires PySCF")
class GeometryRestartTests(unittest.TestCase):
    symbols = ("H", "H")
    geometry = np.array([[0., 0., 0.], [0., 0., 1.7]])
    settings = Settings("sto-3g", "HF")

    def test_cartesian_terminal_checkpoint_is_requalified_and_mismatch_preserves_it(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "checkpoints"
            first = optimize_ground(self.symbols, self.geometry, self.settings,
                                    optimizer="cartesian", optimization_checkpoint=folder)
            session = _ElectronicSession(self.symbols, self.geometry, self.settings)
            session.configure_optimization("cartesian", folder, True, "isolated", None)
            minima, diagnostics = _prepare_ground(session)
            np.testing.assert_array_equal(minima[0][0].coordinates, first)
            self.assertEqual(diagnostics["checkpoint"]["restored_stages"], {"S0": "requalified_terminal_geometry"})

            stage = folder / "minima" / "S0.npz"
            original = stage.read_bytes()
            with self.assertRaisesRegex(ValueError, "different calculation"):
                optimize_ground(self.symbols, self.geometry + .01, self.settings, optimizer="cartesian",
                                optimization_checkpoint=folder, resume_optimization=True)
            self.assertEqual(stage.read_bytes(), original)

            stage.write_bytes(b"incomplete file")
            with self.assertRaisesRegex(ValueError, "invalid optimization checkpoint"):
                _ElectronicSession(self.symbols, self.geometry, self.settings).configure_optimization(
                    "cartesian", folder, True, "isolated", None,
                )
            self.assertEqual(stage.read_bytes(), b"incomplete file")

    def test_signed_excited_anchor_is_rebuilt_after_eigenvector_sign_change(self):
        with TemporaryDirectory() as directory:
            session = _ElectronicSession(self.symbols, self.geometry, self.settings)
            session.configure_optimization("cartesian", directory, False, "isolated", 0)
            ground = session.ground(self.geometry)
            root = session.start_tracking(ground, 0)
            session.optimization_checkpoint.save("S1", root, root, root.total_gradient(), False)

            new_session = _ElectronicSession(self.symbols, self.geometry, self.settings)
            new_session.configure_optimization("cartesian", directory, True, "isolated", 0)
            new_ground = new_session.ground(self.geometry)
            calculate = new_session._calculate

            def flip_phase(coordinates, count, seed):
                point = calculate(coordinates, count, seed)
                return replace(point, amplitudes=-point.amplitudes, transition_dipoles_au=-point.transition_dipoles_au)

            with patch.object(new_session, "_calculate", side_effect=flip_phase):
                new_root = new_session.start_tracking(new_ground, 0)
                data = new_session.optimization_checkpoint.load("S1", new_root)
                restored = new_session.restore_optimization_point(new_root, "S1", data)
            self.assertEqual(restored.root, root.root)
            self.assertEqual(restored.phase, -root.phase)
            np.testing.assert_allclose(restored.dipole, root.dipole, atol=1e-10, rtol=0)
            np.testing.assert_allclose(new_root.dipole, root.dipole, atol=1e-10, rtol=0)

    @unittest.skipUnless(find_spec("geometric") is not None, "requires geomeTRIC")
    def test_actual_geometric_restarts_from_last_accepted_geometry(self):
        gradient = _ElectronicSession._ground_gradient
        gradients = 0

        def interrupt_after_a_trial(session, reference, shape):
            nonlocal gradients
            gradients += 1
            if gradients == 3:
                raise ElectronicConvergenceError("synthetic interruption")
            return gradient(session, reference, shape)

        with TemporaryDirectory() as directory:
            folder = Path(directory) / "checkpoints"
            with patch.object(_ElectronicSession, "_ground_gradient", interrupt_after_a_trial):
                with self.assertRaisesRegex(ElectronicConvergenceError, "synthetic interruption"):
                    optimize_ground(self.symbols, self.geometry, self.settings, optimizer="geometric",
                                    optimization_checkpoint=folder)
            path = folder / "minima" / "S0.npz"
            with np.load(path, allow_pickle=False) as record:
                self.assertFalse(bool(record["optimizer_converged"]))
                self.assertFalse(np.array_equal(record["coordinates"], self.geometry))

            session = _ElectronicSession(self.symbols, self.geometry, self.settings)
            session.configure_optimization("geometric", folder, True, "isolated", None)
            minima, diagnostics = _prepare_ground(session)
            final = minima[0][0].coordinates
            self.assertAlmostEqual(np.linalg.norm(final[1] - final[0]), 1.3459194, places=5)
            self.assertEqual(diagnostics["checkpoint"]["restored_stages"], {"S0": "geometry_restart"})
            self.assertEqual(diagnostics["geometric_converged_searches"], 1)
            with np.load(path, allow_pickle=False) as record:
                self.assertTrue(bool(record["optimizer_converged"]))

    @unittest.skipUnless(find_spec("geometric") is not None, "requires geomeTRIC")
    def test_optimizer_status_and_independent_gradient_are_required(self):
        from geometric.errors import GeomOptNotConvergedError
        from geometric.nifty import bohr2ang

        with patch("geometric.optimize.Optimize", side_effect=GeomOptNotConvergedError("forced native failure")):
            with self.assertRaisesRegex(ElectronicConvergenceError, "geomeTRIC failed to converge"):
                optimize_ground(self.symbols, self.geometry, self.settings, optimizer="geometric")
        with patch("geometric.optimize.Optimize", return_value=SimpleNamespace(xyzs=[self.geometry * bohr2ang])):
            with self.assertRaisesRegex(ElectronicConvergenceError, "maximum per-atom gradient"):
                optimize_ground(self.symbols, self.geometry, self.settings, optimizer="geometric")


class CharacterFollowingTests(unittest.TestCase):
    def _session(self, ambiguous=False):
        session = _ElectronicSession.__new__(_ElectronicSession)
        session.tracked_cache = OrderedDict()
        session.tracked_cache_hits = 0
        session.overlaps, session.gaps, session.visited_roots = [], [], set()
        session.root_dimension = session.root_search_limit = 2
        session.character_rank_changes = 0

        def calculate(coordinates, count, seed):
            displacement = coordinates[0, 0]
            amplitudes = np.eye(2)[:, None, :]
            if displacement >= 0.001:
                amplitudes = amplitudes[::-1] * -1
            gap = 0.00001 if ambiguous and -0.002 <= displacement <= 0.003 else 0.02
            return SimpleNamespace(amplitudes=amplitudes, excitation_energies_hartree=np.array([.2, .2 + gap]))

        def match(previous, candidate):
            return track_state(
                previous.phase * previous.point.amplitudes[previous.root], candidate.amplitudes,
                np.eye(1), np.eye(2), candidate_energies_hartree=candidate.excitation_energies_hartree,
                minimum_margin=.1, minimum_gap_hartree=1e-4,
            )

        session._calculate = calculate
        session._match = match
        coordinates = np.array([[-0.016, 0., 0.], [0., 0., 1.]])
        center = _TrackedPoint(coordinates, calculate(coordinates, 2, None), 0, 1)
        session.anchors = [center]
        return session, center

    def test_character_can_change_rank_with_signed_confirmation(self):
        session, center = self._session()
        target = center.coordinates.copy()
        target[0, 0] = .016
        result = session.character_point(target, center)
        self.assertEqual((result.root, result.phase), (1, -1))
        self.assertEqual(session.character_rank_changes, 1)
        self.assertEqual(session.visited_roots, {0, 1})
        with self.assertRaisesRegex(StateTrackingError, "energy rank"):
            session.isolated_point(target, center)

    def test_character_rejects_path_crossing_near_degenerate_sample(self):
        session, center = self._session(ambiguous=True)
        target = center.coordinates.copy()
        target[0, 0] = .016
        with self.assertRaisesRegex(StateTrackingError, "near-degenerate"):
            session.character_point(target, center)
        self.assertEqual(len(session.tracked_cache), 0)
        self.assertEqual(session.character_rank_changes, 0)


@unittest.skipUnless(find_spec("geometric") is not None, "requires geomeTRIC")
class GeometricAnchorTests(unittest.TestCase):
    def setUp(self):
        self.initial_geometry = np.array([[0., 0., 0.], [0., 0., 1.7]])
        self.rejected_geometry = np.array([[0., 0., 0.], [0., 0., 1.8]])
        self.accepted_geometry = np.array([[0., 0., 0.], [0., 0., 1.75]])
        molecule = SimpleNamespace(natm=2, atom_pure_symbol=lambda index: "H")
        self.initial = SimpleNamespace(
            coordinates=self.initial_geometry, point=SimpleNamespace(mol=molecule), energy=0., root=0, phase=1,
        )

    def test_rejection_and_hit_do_not_move_anchor_or_checkpoint(self):
        from geometric.nifty import bohr2ang

        calls = []
        checkpoints = []

        def evaluate(coordinates, anchor):
            calls.append((coordinates, anchor))
            rejected = np.array_equal(coordinates, self.rejected_geometry)
            # Tracking the accepted step from the rejected root would also
            # carry the wrong root and dipole sign.
            changed = rejected or anchor.root == 1
            return SimpleNamespace(
                coordinates=coordinates, root=int(changed), phase=-1 if changed else 1, energy=float(rejected),
            )

        def driver(initial_coordinates, molecule, internal, engine, folder, params, print_info):
            engine.calc(initial_coordinates, folder)
            engine.calc(self.rejected_geometry.ravel(), folder)
            engine.load_guess_files(folder)
            self.assertFalse(checkpoints)
            engine.calc(self.rejected_geometry.ravel(), folder)
            engine.load_guess_files(folder)
            engine.calc(self.accepted_geometry.ravel(), folder)
            self.assertFalse(checkpoints)
            engine.save_guess_files(folder)
            return SimpleNamespace(xyzs=[self.accepted_geometry * bohr2ang])

        with patch("geometric.optimize.Optimize", side_effect=driver):
            final, diagnostics = optimize_geometric(
                evaluate, self.initial, lambda point: np.zeros_like(point.coordinates), "S1",
                stationary_tolerance=1e-5, save=lambda point, terminal: checkpoints.append((point, terminal)),
            )
        self.assertEqual(diagnostics["optimization_trial_cache_hits"], 1)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(anchor is self.initial for _, anchor in calls))
        self.assertEqual((final.root, final.phase), (0, 1))
        self.assertEqual(checkpoints, [(final, False), (final, True)])

    def test_new_anchor_requires_rechecking_previously_evaluated_geometry(self):
        known_states = {}

        def evaluate(coordinates, anchor):
            key = coordinates.tobytes()
            phase = -1 if anchor.root == 1 else 1
            if key in known_states and known_states[key] != phase:
                raise StateTrackingError("cached geometry has a different signed match from the new anchor")
            known_states[key] = phase
            return SimpleNamespace(coordinates=coordinates, root=1, phase=phase, energy=0.)

        def driver(initial_coordinates, molecule, internal, engine, folder, params, print_info):
            engine.calc(self.rejected_geometry.ravel(), folder)
            engine.load_guess_files(folder)
            engine.calc(self.accepted_geometry.ravel(), folder)
            engine.save_guess_files(folder)
            engine.calc(self.rejected_geometry.ravel(), folder)

        with patch("geometric.optimize.Optimize", side_effect=driver):
            with self.assertRaisesRegex(StateTrackingError, "different signed match"):
                optimize_geometric(
                    evaluate, self.initial, lambda point: np.zeros_like(point.coordinates), "S1",
                    stationary_tolerance=1e-5,
                )


class SaddleRestartTests(unittest.TestCase):
    def test_eigenvector_sign_flip_preserves_checkpoint_branch_labels(self):
        geometry = np.array([[0., 0., -1.], [0., 0., 1.]])

        def evaluate(coordinates, previous=None):
            bond = coordinates[1] - coordinates[0]
            length = np.linalg.norm(bond)
            s = length - 2.
            gradient = 4 * s * (s**2 - .16) * np.stack((-bond, bond)) / length
            return _GroundPoint(coordinates, None, (s**2 - .16)**2, gradient, None, 0., ())

        def curvature(point):
            bond = point.coordinates[1] - point.coordinates[0]
            length = np.linalg.norm(bond)
            axis = np.concatenate((-bond, bond)) / length
            return _atomic_hessian((12 * (length - 2.)**2 - .64) * np.outer(axis, axis))

        branches = {}
        resuming = False

        def load(stage, seed):
            if not resuming:
                return None
            starting, point, converged = branches[stage]
            np.testing.assert_allclose(starting, seed.coordinates, atol=1e-12, rtol=0)
            return {"optimizer_converged": converged, "point": point}

        checkpoint = SimpleNamespace(
            folder="test", load=load,
            save=lambda stage, seed, point, force, converged: branches.update(
                {stage: (seed.coordinates, point, converged)}
            ),
        )
        session = SimpleNamespace(
            optimizer="cartesian", optimizer_selection={}, optimization_checkpoint=checkpoint,
            restore_optimization_point=lambda seed, stage, data: data["point"],
        )

        def minima():
            return _find_minima(evaluate, curvature, evaluate(geometry), np.ones(2), "S0",
                                qualify_stationary=lambda point: None, session=session)

        expected, _ = minima()
        self.assertEqual(set(branches), {"S0", "S0_minus", "S0_plus"})
        resuming = True
        eigh = np.linalg.eigh

        def flipped(matrix):
            values, vectors = eigh(matrix)
            return values, -vectors

        with patch("pyscf_esd.electronic_workflow.np.linalg.eigh", side_effect=flipped):
            actual, diagnostics = minima()
        self.assertEqual(len(actual), 2)
        for old, new in zip(expected, actual):
            np.testing.assert_array_equal(old[0].coordinates, new[0].coordinates)
        self.assertEqual(set(diagnostics["checkpoint"]["restored_stages"]), set(branches))
