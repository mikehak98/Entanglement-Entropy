# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
1+1D lattice: the exact (N -> infinity; continuum-dispersion)
momentum correlator P, built by numerically integrating the tight-binding
dispersion relation, rather than diagonalizing a finite K matrix.

No angular/radial quantum number: a single P_full fully specifies the
system, with unit weight, like the other 1D lattices.
"""

import numpy as np
from scipy import integrate

KIND = 'full_P'  # this lattice provides a full-lattice momentum correlator P

_CON = np.sqrt(2) / np.pi


#def _correlator(i, j):
#    """Compute the full momentum correlator via a 1D integral over the finite
#    lattice dispersion relation omega(k) = sqrt(4 sin^2(k/2)) (m=0)."""
#    integrand = lambda k: np.sqrt(4 * np.sin(k / 2) ** 2) * np.sin(k * i) * np.sin(k * j)
#    return integrate.quad(integrand, -np.pi, np.pi)[0] * _CON


#def build_full_P(N, qn=None):
#    """Returns the full-lattice momentum covariance matrix P_full of size N x N."""
#    P = np.zeros((N, N))
#    for i in range(N):
#        for j in range(N):
#            P[i, j] = _correlator(i + 1, j + 1)
#    return P

def _I(m):
    # ∫_{-π}^{π} 2|sin(k/2)| cos(m k) dk, for integer m
    return 4.0 / (1.0 - 4.0 * m.astype(float) ** 2)

def build_full_P(N, qn=None):
    idx = np.arange(1, N + 1)
    d = idx[:, None] - idx[None, :]
    s = idx[:, None] + idx[None, :]
    return _CON * (_I(d) - _I(s))


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    """No quantum number for 1+1D: apply weight 1, regardless
    of qn_max (accepted only for interface uniformity)."""
    yield None, 1.0
