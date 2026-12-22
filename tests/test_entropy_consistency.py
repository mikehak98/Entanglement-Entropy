# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Cross-representation and invariance checks; not independent physics tests."""

import numpy as np
import pytest

from lattices import chain_1d, continuum_1d
from methods import block_decomp_method, cov_matrix_methods
from utils.runner import compute_entropy


@pytest.mark.parametrize("N,n_b", [(5, 1), (7, 3), (9, 8)])
def test_entropy_methods_agree_for_finite_chain(N, n_b):
    covariance = compute_entropy(chain_1d, cov_matrix_methods, N=N, n_b=n_b)
    block = compute_entropy(chain_1d, block_decomp_method, N=N, n_b=n_b)
    assert covariance == pytest.approx(block, rel=1e-9, abs=1e-11)


def test_entropy_methods_agree_for_full_P_lattice():
    covariance = compute_entropy(continuum_1d, cov_matrix_methods, N=6, n_b=2)
    block = compute_entropy(continuum_1d, block_decomp_method, N=6, n_b=2)
    assert covariance == pytest.approx(block, rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("method", [cov_matrix_methods, block_decomp_method])
def test_global_positive_scaling_of_K_does_not_change_entropy(method):
    # K -> alpha K rescales X and P inversely, leaving entropy invariant.
    K = chain_1d.build_K(7)
    reference = method.entropy_from_K(K, n_b=3)

    for scale in (0.25, 3.0):
        actual = method.entropy_from_K(scale * K, n_b=3)
        assert actual == pytest.approx(reference, rel=1e-9, abs=1e-11)


def test_complementary_oscillators_have_equal_entropy(
    coupled_two_oscillators,
):
    K, _ = coupled_two_oscillators
    permuted = K[::-1, ::-1]

    for method in (cov_matrix_methods, block_decomp_method):
        first = method.entropy_from_K(K, n_b=1)
        second = method.entropy_from_K(permuted, n_b=1)
        assert first == pytest.approx(second, rel=1e-12, abs=1e-13)


@pytest.mark.parametrize("method", [cov_matrix_methods, block_decomp_method])
def test_nearly_degenerate_two_mode_spectrum_matches_analytic_result(method):
    # The exact two-mode expression remains usable when its eigenvalues nearly
    # coincide; this checks the small entropy as well as numerical stability.
    a = 2.0
    coupling = 1e-3
    K = np.array([[a, coupling], [coupling, a]])
    lambda_plus = a + coupling
    lambda_minus = a - coupling
    nu = np.sqrt(
        (2 + np.sqrt(lambda_plus / lambda_minus) + np.sqrt(lambda_minus / lambda_plus))
        / 16
    )
    expected = (nu + 0.5) * np.log(nu + 0.5) - (nu - 0.5) * np.log(nu - 0.5)

    actual = method.entropy_from_K(K, n_b=1)
    assert np.isfinite(actual)
    assert actual == pytest.approx(expected, rel=1e-7, abs=1e-13)


def test_square_region_translation_and_reordering_preserve_entropy():
    from lattices import square_lattice_2d

    square_lattice_2d.use_computed_tables(N=4, n_quad=32, m=1.0)
    region = np.array([[0, 0], [1, 0], [0, 1]])
    translated = region + np.array([5, -3])
    reordered = region[[2, 0, 1]]

    def entropy_for(coordinates):
        X, P = square_lattice_2d.build_reduced_XP(coordinates)
        return cov_matrix_methods.entropy_from_reduced_XP(X, P)

    reference = entropy_for(region)
    assert entropy_for(translated) == pytest.approx(reference, rel=1e-12)
    assert entropy_for(reordered) == pytest.approx(reference, rel=1e-12)
