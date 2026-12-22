# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Tests for block reduction and its analytically checkable entropy routes."""

import numpy as np
import pytest

from methods import block_decomp_method
from methods.helpers import _beta_gamma, _mode_entropies, _whitened_beta


def _occupation_entropy(xi):
    return -np.log(1 - xi) - xi * np.log(xi) / (1 - xi)


def test_beta_gamma_match_block_matrix_algebra():
    # Diagonal A and B make 1/2 B.T @ inv(A) @ B exact by inspection.
    A = np.diag([2.0, 4.0])
    B = np.diag([1.0, 2.0])
    C = np.diag([3.0, 5.0])

    beta, gamma = _beta_gamma(A, B, C)
    np.testing.assert_allclose(beta, np.diag([0.25, 0.5]), atol=1e-15)
    np.testing.assert_allclose(gamma, np.diag([2.75, 4.5]), atol=1e-15)


def test_whitened_beta_matches_known_diagonal_eigensystem():
    # With diagonal Gamma, whitening divides each Beta entry by Gamma's entry.
    beta = np.diag([0.25, 0.5])
    gamma = np.diag([2.75, 4.5])

    actual = _whitened_beta(beta, gamma)
    expected = np.diag([0.25 / 2.75, 0.5 / 4.5])
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


def test_mode_entropies_zero_and_nonzero_modes():
    beta_prime = np.diag([0.0, 0.6])
    xi = 0.6 / (1 + np.sqrt(1 - 0.6**2))

    actual = _mode_entropies(beta_prime)
    np.testing.assert_allclose(
        actual, [0.0, _occupation_entropy(xi)], rtol=1e-13, atol=1e-14
    )


def test_entropy_from_K_matches_independent_two_oscillator_reference(
    coupled_two_oscillators,
):
    # This analytic oracle is shared with the covariance-method test.
    K, expected = coupled_two_oscillators
    actual = block_decomp_method.entropy_from_K(K, n_b=1)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-13)


def test_diagonal_Omega_and_full_system_have_zero_entropy():
    omega = np.diag([0.75, 1.0, 2.0])
    assert block_decomp_method.entropy_from_Omega(omega, n_b=1) == 0.0

    coupled_omega = np.array([[1.5, 0.1], [0.1, 1.2]])
    assert block_decomp_method.entropy_from_Omega(
        coupled_omega, n_b=2
    ) == pytest.approx(0.0, abs=1e-12)


def test_entropy_from_Omega_and_full_P_preserve_the_same_result(
    coupled_two_oscillators,
):
    K, expected = coupled_two_oscillators
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    omega = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T

    assert block_decomp_method.entropy_from_Omega(omega, n_b=1) == pytest.approx(
        expected, rel=1e-12, abs=1e-13
    )
    assert block_decomp_method.entropy_from_full_P(0.5 * omega, n_b=1) == pytest.approx(
        expected, rel=1e-12, abs=1e-13
    )
