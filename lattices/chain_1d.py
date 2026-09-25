"""
1+1D lattice: a simple chain of coupled oscillators.
K = tridiagonal(-1, 2, -1). No angular/radial quantum number -- a single
K fully specifies the system, with unit degeneracy.
"""

import numpy as np

KIND = 'K'  # this lattice provides a coupling matrix K


def build_K(N, qn=None):
    # qn is accepted (and ignored) so this lattice has the same call
    # signature as disk_2d / sphere_3d, letting the runner treat all
    # lattices uniformly.
    K = np.zeros((N, N))
    np.fill_diagonal(K, 2)
    idx = np.arange(N - 1)
    K[idx, idx + 1] = -1
    K[idx + 1, idx] = -1
    return K


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    """No extra quantum number for 1+1D: one term, weight 1, regardless
    of qn_max (accepted only for interface uniformity)."""
    yield None, 1.0
