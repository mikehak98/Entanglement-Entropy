"""
1+1D 'route 3': closed-form (digamma-based) analytic expressions for the
position and momentum correlators of the entangling region directly. This
is the exact continuum answer with N already taken to infinity
analytically -- there is no lattice size N at all, only the entangling
region size n_b.

Because there is no larger lattice and no complement region, this
construction has no "full" matrices and no notion of tracing anything
out -- it only ever produces the already-reduced X_reduced, P_reduced.

Only compatible with methods.cassini (via entropy_from_reduced_XP).
NOT compatible with methods.srednicki, which fundamentally needs a
complement region to trace out; there is no way to construct one here.
"""

import numpy as np
from scipy.special import psi

KIND = 'reduced_XP'  # this lattice provides the entangling region's covariance directly

_CON = 1 / (4 * np.pi)


def _P(i, j):
    return _CON * (psi(0.5 - i - j) + psi(0.5 + i + j) - psi(0.5 + i - j) - psi(0.5 - i + j))


def _X(i, j):
    return -(4 * i * j) / (np.pi * (2 * (i ** 4 + j ** 4) - (i ** 2 + j ** 2) - 4 * i ** 2 * j ** 2 + 1 / 8))


def build_reduced_XP(n_b, qn=None):
    idx = np.arange(1, n_b + 1)
    I, J = np.meshgrid(idx, idx, indexing='ij')
    P_reduced = _P(I, J)
    X_reduced = _X(I, J)
    return X_reduced, P_reduced


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    yield None, 1.0
