# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
1+1D lattice: closed-form (digamma-based) analytic expressions for the
position and momentum correlators of the entangling region directly. This
is the exact continuum answer with N already taken to infinity
analytically -- there is no lattice size N at all, only the entangling
region size n_b.

Because there is no larger lattice and no complement region, this
construction has no "full" matrices and no notion of tracing anything
out -- it only ever produces the already-reduced X_reduced, P_reduced.
"""

import numpy as np
from scipy.special import psi

KIND = 'reduced_XP'  # this lattice provides the entangling region's covariance directly

_CON = 1 / (4 * np.pi)


def _P(i, j):
    """Closed-form expression for the momentum correlator of
    the entangling region."""
    return _CON * (psi(0.5 - i - j) + psi(0.5 + i + j) \
                        - psi(0.5 + i - j) - psi(0.5 - i + j))


def _X(i, j):
    """Closed-form expression for the position correlator of
    the entangling region."""
    return -(4 * i * j) / (np.pi * (2 * (i ** 4 + j ** 4) \
                    - (i ** 2 + j ** 2) - 4 * i ** 2 * j ** 2 + 1 / 8))


def build_reduced_XP(n_b, qn=None):
    """Returns the closed-form position/momentum covariance matrices
    restricted to the entangling region of size n_b. The qn argument is
    accepted (and ignored) so this lattice has the same call signature as
    qn-dependent Hamiltonians, letting the runner treat all lattices uniformly."""
    idx = np.arange(1, n_b + 1)
    I, J = np.meshgrid(idx, idx, indexing='ij')
    P_reduced = _P(I, J)
    X_reduced = _X(I, J)
    return X_reduced, P_reduced


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    """No quantum number for 1+1D: apply weight 1, regardless
    of qn_max (accepted only for interface uniformity)."""
    yield None, 1.0
