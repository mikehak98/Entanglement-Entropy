# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Independent integration references for correlators and finite-size behavior."""

import numpy as np
import pytest
from scipy.integrate import quad

from lattices import closed_form_1d, continuum_1d
from methods import cov_matrix_methods
from utils.runner import compute_entropy


@pytest.mark.numerical
def test_continuum_P_entries_match_independent_high_accuracy_integrals():
    # Reintegrate the documented dispersion integrand with tighter tolerances,
    # splitting at its cusp at k=0.
    N = 3
    actual = continuum_1d.build_full_P(N)
    expected = np.empty((N, N))

    for i in range(1, N + 1):
        for j in range(1, N + 1):
            integrand = lambda k: (
                np.sqrt(4 * np.sin(k / 2) ** 2) * np.sin(k * i) * np.sin(k * j)
            )
            integral, _ = quad(
                integrand,
                -np.pi,
                np.pi,
                points=[0.0],
                epsabs=1e-13,
                epsrel=1e-13,
            )
            expected[i - 1, j - 1] = integral * np.sqrt(2) / np.pi

    assert actual.shape == (N, N)
    np.testing.assert_allclose(actual, actual.T, atol=1e-14)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def test_closed_form_one_site_correlators_match_analytic_values():
    # At i=j=1, the X expression reduces to 32/(15 pi); the digamma
    # recurrence makes the P bracket 16/3, giving P=4/(3 pi).
    X, P = closed_form_1d.build_reduced_XP(n_b=1)
    assert X.shape == P.shape == (1, 1)
    assert X[0, 0] == pytest.approx(32 / (15 * np.pi), rel=1e-14)
    assert P[0, 0] == pytest.approx(4 / (3 * np.pi), rel=1e-14)


def test_closed_form_correlator_matrices_are_symmetric():
    X, P = closed_form_1d.build_reduced_XP(n_b=4)
    assert X.shape == P.shape == (4, 4)
    np.testing.assert_allclose(X, X.T, rtol=0, atol=1e-14)
    np.testing.assert_allclose(P, P.T, rtol=0, atol=1e-14)


@pytest.mark.numerical
def test_finite_continuum_entropy_approaches_closed_form_result():
    # The closed-form lattice supplies the independent N -> infinity reference.
    region_size = 4
    exact = compute_entropy(
        closed_form_1d,
        cov_matrix_methods,
        N=None,
        n_b=region_size,
    )
    finite_values = [
        compute_entropy(
            continuum_1d,
            cov_matrix_methods,
            N=N,
            n_b=region_size,
        )
        for N in (8, 16, 24)
    ]
    errors = [abs(value - exact) for value in finite_values]

    assert errors[1] < errors[0]
    assert errors[2] < errors[1]
    assert errors[2] < 1e-2
