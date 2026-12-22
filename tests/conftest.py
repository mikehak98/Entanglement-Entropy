# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

import numpy as np
import pytest

from lattices import square_lattice_2d


@pytest.fixture(autouse=True)
def reset_square_lattice_tables(monkeypatch):
    # The square-lattice module stores tables globally; isolate each test.
    monkeypatch.setattr(square_lattice_2d, "_X_TABLE", None)
    monkeypatch.setattr(square_lattice_2d, "_P_TABLE", None)


@pytest.fixture
def coupled_two_oscillators():  # Analytic oracle for further tests.
    # For symmetric K, the normal-mode eigenvalues are a +/- coupling.
    # The first site's covariance gives the analytic symplectic eigenvalue
    # used by both entropy methods; this is independent of their algorithms.
    a = 2.0
    coupling = -0.5
    K = np.array([[a, coupling], [coupling, a]])
    lambda_plus = a + coupling
    lambda_minus = a - coupling
    nu = np.sqrt(
        (2 + np.sqrt(lambda_plus / lambda_minus) + np.sqrt(lambda_minus / lambda_plus))
        / 16
    )
    expected_entropy = (nu + 0.5) * np.log(nu + 0.5) - (nu - 0.5) * np.log(nu - 0.5)
    return K, expected_entropy
