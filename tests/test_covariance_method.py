# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Analytical and structural checks for covariance-matrix entropy routes."""

import numpy as np
import pytest

from methods import cov_matrix_methods


def _single_mode_entropy(nu):
    # Von Neumann entropy for one Gaussian mode with symplectic eigenvalue nu.
    return (nu + 0.5) * np.log(nu + 0.5) - (nu - 0.5) * np.log(nu - 0.5)


def test_reduced_vacuum_mode_has_zero_entropy():
    result = cov_matrix_methods.entropy_from_reduced_XP(
        np.array([[0.5]]), np.array([[0.5]])
    )
    assert result == 0.0


@pytest.mark.parametrize("nu", [0.75, 1.0, 1.5])
def test_reduced_single_mode_matches_analytic_entropy(nu):
    result = cov_matrix_methods.entropy_from_reduced_XP(
        np.array([[nu]]), np.array([[nu]])
    )
    assert result == pytest.approx(_single_mode_entropy(nu), rel=1e-13)


def test_reduced_mode_threshold_suppresses_only_near_vacuum_noise():
    near_threshold = 0.5 + 0.5e-10
    above_threshold = 0.5 + 2e-10

    suppressed = cov_matrix_methods.entropy_from_reduced_XP(
        np.array([[near_threshold]]), np.array([[near_threshold]])
    )
    retained = cov_matrix_methods.entropy_from_reduced_XP(
        np.array([[above_threshold]]), np.array([[above_threshold]])
    )

    assert suppressed == 0.0
    assert retained > 0.0


def test_reduced_independent_modes_sum_the_single_mode_entropies():
    # Diagonal X and P prescribe the symplectic eigenvalues directly.
    symplectic_eigenvalues = np.array([0.5, 0.8, 1.25])
    covariance = np.diag(symplectic_eigenvalues)
    expected = sum(
        0.0 if nu == 0.5 else _single_mode_entropy(nu) for nu in symplectic_eigenvalues
    )

    result = cov_matrix_methods.entropy_from_reduced_XP(covariance, covariance)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-13)


@pytest.mark.parametrize("n_b", [1, 2])
def test_full_XP_restricts_to_the_leading_subsystem(n_b):
    X_full = np.diag([0.7, 0.9, 1.2])
    P_full = np.diag([0.8, 0.6, 1.1])
    expected = cov_matrix_methods.entropy_from_reduced_XP(
        X_full[:n_b, :n_b], P_full[:n_b, :n_b]
    )
    actual = cov_matrix_methods.entropy_from_full_XP(X_full, P_full, n_b)
    assert actual == pytest.approx(expected, rel=1e-13, abs=1e-14)


def test_entropy_from_K_matches_independent_two_oscillator_reference(
    coupled_two_oscillators,
):
    # The fixture derives this reference from the two normal-mode frequencies.
    K, expected = coupled_two_oscillators
    actual = cov_matrix_methods.entropy_from_K(K, n_b=1)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-13)


def test_diagonal_K_and_full_system_have_zero_entropy():
    diagonal = np.diag([0.75, 1.0, 2.0])
    assert cov_matrix_methods.entropy_from_K(diagonal, n_b=1) == 0.0

    from lattices.chain_1d import build_K

    chain_K = build_K(5)
    assert cov_matrix_methods.entropy_from_K(chain_K, n_b=5) == pytest.approx(
        0.0, abs=1e-12
    )


def test_full_P_route_has_zero_entropy_for_independent_modes():
    P_full = np.diag([0.7, 1.0, 1.5])
    result = cov_matrix_methods.entropy_from_full_P(P_full, n_b=1)
    assert result == pytest.approx(0.0, abs=1e-13)
