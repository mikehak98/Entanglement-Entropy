"""
3+1D radial lattice for a ball region. K depends on the angular momentum
quantum number l, with degeneracy (2l+1) from the 3D spherical harmonics.

This replaces the earlier separate ball_3d.py (Cassini) and sphere_3d.py
(Srednicki) modules: once both scripts' boundary treatments were
reconciled to use the same K[0,0] = 9/4 + l(l+1) inner-boundary
regularization, the two lattices became numerically identical, so there
is no reason to maintain two copies. It is compatible with both
methods.cassini and methods.srednicki (KIND='K').

Note: the off-diagonal coupling starts at index 1, i.e. K[0,1] and K[1,0]
are left at 0 -- site 0 has no coupling to site 1. This matches the
original Cassini 3+1D script's construction and has been preserved as-is.
"""

import numpy as np

KIND = 'K'  # this lattice provides a coupling matrix K


def build_K(N, qn):
    l = qn
    K = np.zeros((N, N))

    i = np.arange(1, N)
    K[i, i] = 2 + (0.5 + l * (l + 1)) / i ** 2
    K[0, 0] = 9 / 4 + l * (l + 1)  # inner-boundary regularization

    idx = np.arange(1, N - 1)
    off = -(idx + 0.5) ** 2 / (idx * (idx + 1))
    K[idx, idx + 1] = off
    K[idx + 1, idx] = off

    return K


def degeneracy(qn):
    """(2l+1) spherical-harmonic degeneracy at angular momentum l."""
    return 2 * qn + 1


def quantum_numbers(qn_max):
    for l in range(qn_max):
        yield l, degeneracy(l)
