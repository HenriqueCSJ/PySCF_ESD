"""Direct determinant checks for the PySCF one-electron contraction."""

import numpy as np
import pytest

from pyscf_esd.antenna_pyscf import cas_one_electron_matrix_element, cas_spin_one_electron_matrix_element


def test_scalar_and_complex_cartesian_operators_in_a_nonorthogonal_ao_basis():
    pytest.importorskip("pyscf.fci")
    orbitals = np.array([
        [.8, -.6, 0., 0.],
        [.3, .4, 0., 0.],
        [0., 0., 1.5, 0.],
        [0., 0., 0., 2.],
    ])
    inverse = np.linalg.inv(orbitals)
    overlap = inverse.T @ inverse
    h_mo = np.arange(1., 17.).reshape(4, 4)
    ao = inverse.T @ h_mo @ inverse
    # |ket> has both active electrons in MO 1. |bra> moves alpha to MO 2.
    ket = np.array([[1., 0.], [0., 0.]])
    bra = np.array([[0., 0.], [1., 0.]])
    args = (orbitals, 1, 2, (1, 1))
    assert cas_one_electron_matrix_element(ao, *args, bra, ket, ao_overlap=overlap) == pytest.approx(h_mo[2, 1])
    assert cas_one_electron_matrix_element(ao, *args, ket, bra) == pytest.approx(h_mo[1, 2])

    magnetic = 1j * (ao - ao.T)
    values = cas_one_electron_matrix_element(np.stack((ao, ao.T, magnetic)), *args, bra, ket)
    np.testing.assert_allclose(values, [h_mo[2, 1], h_mo[1, 2], 1j * (h_mo[2, 1] - h_mo[1, 2])])
    reverse = cas_one_electron_matrix_element(magnetic, *args, ket, bra)
    assert reverse == pytest.approx(values[2].conjugate())

    expected_diagonal = 2 * h_mo[0, 0] + 2 * h_mo[1, 1]
    assert cas_one_electron_matrix_element(ao, *args, ket, ket) == pytest.approx(expected_diagonal)
    assert cas_one_electron_matrix_element(ao, *args, ket, 1j * ket) == pytest.approx(1j * expected_diagonal)
    singlet = np.array([[0., 1.], [1., 0.]]) / np.sqrt(2.)
    triplet = np.array([[0., 1.], [-1., 0.]]) / np.sqrt(2.)
    assert cas_one_electron_matrix_element(ao, *args, singlet, triplet) == pytest.approx(0., abs=1e-12)
    with pytest.raises(ValueError, match="orthonormal"):
        cas_one_electron_matrix_element(ao, *args, bra, ket, ao_overlap=np.eye(4))


def test_determinant_phase_with_different_alpha_and_beta_occupations():
    pytest.importorskip("pyscf.fci")
    # PySCF alpha strings are 011, 101, 110; beta is vacuum. Moving the
    # electron in orbital 0 to orbital 2 crosses the spectator in orbital 1.
    h_mo = np.zeros((3, 3))
    h_mo[2, 0] = 2.
    bra = np.array([0., 0., np.exp(.7j)])
    ket = np.array([np.exp(-.3j), 0., 0.])
    result = cas_one_electron_matrix_element(h_mo, np.eye(3), 0, 3, (2, 0), bra, ket)
    assert result == pytest.approx(-2 * np.exp(-1j))


def test_rejects_incompatible_sectors_and_roots_before_native_call():
    args = (np.eye(2), np.eye(2), 0, 2)
    with pytest.raises(ValueError, match="explicit"):
        cas_one_electron_matrix_element(*args, 1, [1., 0.], [0., 1.])
    with pytest.raises(ValueError, match="cannot exceed"):
        cas_one_electron_matrix_element(*args, (3, 0), [1.], [1.])
    with pytest.raises(ValueError, match="layout"):
        cas_one_electron_matrix_element(*args, (1, 0), [[1., 0.]], [[0., 1.]])
    with pytest.raises(ValueError, match="normalized"):
        cas_one_electron_matrix_element(*args, (1, 0), [1., 1.], [0., 1.])
    with pytest.raises(ValueError, match="orthogonal"):
        cas_one_electron_matrix_element(*args, (1, 0), [1., 0.], np.sqrt([.5, .5]))


def test_cross_sector_spin_flip_preserves_fermion_sign_and_complex_phase():
    pytest.importorskip("pyscf.fci")
    # In PySCF order ket = |0α,0β> and bra = |1α,0α>. Removing 0β crosses
    # the alpha spectator. Creating 1α crosses no electron.
    bra = np.array([[np.exp(.7j)]])
    ket = np.array([[np.exp(-.3j), 0.], [0., 0.]])
    h = np.zeros((2, 2, 3, 3), dtype=complex)
    amplitude = 2. - .5j
    h[0, 1, 2, 1] = amplitude
    h[1, 0, 1, 2] = amplitude.conjugate()
    h[0, 0, 0, 0] = 8.
    h[1, 1, 0, 0] = 10.
    args = (np.eye(3), 1, 2)
    expected = -np.exp(-1j) * amplitude
    np.testing.assert_allclose(
        cas_spin_one_electron_matrix_element(np.stack((h, 2 * h)), *args, (2, 0), (1, 1), bra, ket),
        [expected, 2 * expected],
    )
    assert cas_spin_one_electron_matrix_element(h, *args, (1, 1), (2, 0), ket, bra) == pytest.approx(
        expected.conjugate(),
    )
    assert cas_spin_one_electron_matrix_element(h, *args, (2, 0), (0, 2), bra, bra) == 0.
    assert cas_spin_one_electron_matrix_element(h, *args, (2, 0), (0, 0), bra, bra) == 0.


def test_spin_diagonal_reduces_to_spin_free_and_includes_both_core_blocks():
    pytest.importorskip("pyscf.fci")
    args = (np.eye(3), 1, 2)
    sector = (1, 1)
    ket = np.array([[0., np.exp(-.3j)], [0., 0.]])
    bra = np.array([[0., 0.], [0., np.exp(.7j)]])
    spatial = np.arange(9.).reshape(3, 3) + 1j * np.eye(3)
    h = np.zeros((2, 2, 3, 3), dtype=complex)
    h[0, 0] = h[1, 1] = spatial
    h[0, 1] = 7. + 2j
    h[1, 0] = 3. - 1j
    expected = cas_one_electron_matrix_element(spatial, *args, sector, bra, ket)
    assert cas_spin_one_electron_matrix_element(h, *args, sector, sector, bra, ket) == pytest.approx(expected)
    h[0, 0] = np.diag([2., 3., 5.])
    h[1, 1] = np.diag([7., 11., 13.])
    assert cas_spin_one_electron_matrix_element(h, *args, sector, sector, ket, ket) == pytest.approx(
        2. + 7. + 3. + 13.,
    )
