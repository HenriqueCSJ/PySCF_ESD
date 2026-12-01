import unittest

import numpy as np

from pyscf_esd.antenna_electronic import SOCStateInteraction, diagonalize_soc, transform_coupling


class SOCStateInteractionTests(unittest.TestCase):
    def test_complex_eigenproblem_and_input_projectors(self):
        soc = np.array([[0, 0.2j], [-0.2j, 0]])
        states = diagonalize_soc([0.5, 0.5], soc)
        np.testing.assert_allclose(states.energies_ev, [0.3, 0.7], atol=1e-14)
        np.testing.assert_allclose(states.basis_character, np.full((2, 2), 0.5), atol=1e-14)
        np.testing.assert_allclose(states.projector_weights([1]), [0.5, 0.5], atol=1e-14)
        np.testing.assert_allclose(states.projector_weights([0, 1]), [1, 1], atol=1e-14)
        hamiltonian = 0.5 * np.eye(2) + soc
        np.testing.assert_allclose(hamiltonian @ states.eigenvectors,
                                   states.eigenvectors * states.energies_ev, atol=1e-14)

    def test_cartesian_strengths_invariant_to_input_state_rephasing(self):
        energies = [0.6, 0.8]
        soc = np.array([[0, 0.31j], [-0.31j, 0]])
        operator = np.stack((
            np.array([[1, 2 + 3j], [2 - 3j, 2]]),
            np.array([[0, -0.2j], [0.2j, 1]]),
            np.array([[2, 0.5], [0.5, -2]]),
        ), axis=2)
        phase = np.exp(1j * np.array([0.39, -0.9]))
        transform = phase.conj()[:, None] * phase[None, :]
        original_states = diagonalize_soc(energies, soc)
        rephased_states = diagonalize_soc(energies, soc * transform)
        original = original_states.transform_cartesian(operator)
        rephased = rephased_states.transform_cartesian(operator * transform[:, :, None])
        np.testing.assert_allclose(original, original.swapaxes(0, 1).conj(), atol=1e-14)
        np.testing.assert_allclose(abs(original) ** 2, abs(rephased) ** 2, atol=1e-13)
        np.testing.assert_allclose(original_states.projector_weights([1]),
                                   rephased_states.projector_weights([1]), atol=1e-14)

    def test_rectangular_tensor_transforms_amplitudes_before_squaring(self):
        initial = diagonalize_soc([0, 0], [[0, 1j], [-1j, 0]])
        final = diagonalize_soc([0, 0, 3], [[0, 0.1j, 0], [-0.1j, 0, 0], [0, 0, 0]])
        lower_final = np.array([-1j, 1, 0]) / np.sqrt(2)
        upper_initial = np.array([1j, 1]) / np.sqrt(2)
        bare = np.outer(lower_final, upper_initial.conj())
        block = np.stack((bare, 1j * bare), axis=-1)
        mixed = transform_coupling(block, final=final, initial=initial)
        strength = np.zeros((3, 2))
        strength[0, 1] = 1
        np.testing.assert_allclose(abs(mixed[..., 0]) ** 2, strength, atol=1e-14)
        np.testing.assert_allclose(mixed[..., 1], 1j * mixed[..., 0], atol=1e-14)
        np.testing.assert_allclose(transform_coupling(bare, final=final, initial=initial),
                                   mixed[..., 0], atol=1e-14)

    def test_validation_rejects_inconsistent_operators_and_bases(self):
        with self.assertRaisesRegex(ValueError, "Hermitian"):
            diagonalize_soc([0, 1], [[0, 1j], [1j, 0]])
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            SOCStateInteraction([0, 1], [[1, 1], [0, 0]])
        states = diagonalize_soc([0, 1], [[0, 0], [0, 0]])
        with self.assertRaisesRegex(ValueError, "distinct"):
            states.projector_weights([0, 0])
        with self.assertRaisesRegex(ValueError, "leading shape"):
            transform_coupling(np.zeros((2, 3)), final=states, initial=states)
        with self.assertRaisesRegex(ValueError, "finite"):
            transform_coupling([[0, np.nan], [0, 0]], final=states, initial=states)
        invalid_operator = np.zeros((2, 2, 3))
        invalid_operator[0, 1, 0] = 1e-25
        with self.assertRaisesRegex(ValueError, "Hermitian"):
            states.transform_cartesian(invalid_operator)
