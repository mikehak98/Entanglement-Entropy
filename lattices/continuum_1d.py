"""
1+1D 'route 2': the exact (infinite-lattice / continuum-dispersion)
momentum correlator P, built by numerically integrating the tight-binding
dispersion relation, rather than diagonalizing a finite K matrix. This is
the N -> infinity limit of lattices/chain_1d.py, computed directly.

No angular/radial quantum number -- a single P_full fully specifies the
system, with unit weight, same as chain_1d.

Only compatible with methods that accept a full_P input (methods.cassini
via entropy_from_full_P, methods.srednicki via entropy_from_full_P using
Omega = 2P). It is NOT a 'K' lattice -- no coupling matrix is ever built.
"""

import numpy as np
from scipy import integrate

KIND = 'full_P'  # this lattice provides a full-lattice momentum correlator P

_CON = np.sqrt(2) / np.pi


def _correlator(i, j):
    integrand = lambda k: np.sqrt(4 * np.sin(k / 2) ** 2) * np.sin(k * i) * np.sin(k * j)
    return integrate.quad(integrand, -np.pi, np.pi)[0] * _CON


def build_full_P(N, qn=None):
    P = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            P[i, j] = _correlator(i + 1, j + 1)
    return P


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    yield None, 1.0
