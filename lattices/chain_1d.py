# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
1+1D lattice: a simple chain of coupled harmonic oscillators, represented by
K = tridiagonal(-1, 2, -1) (see [1,2,3] for derivation). No angular/radial 
quantum number, a single K fully specifies the system.
"""

import numpy as np

KIND = 'K'  # signals that the lattice provides a coupling matrix, not direct correlators

def build_K(N, qn=None):
    # qn is accepted (and ignored) so this lattice has the same call
    # signature as qn-dependent Hamiltonians, letting the runner treat
    # all lattices uniformly
    K = np.zeros((N, N))
    np.fill_diagonal(K, 2)
    idx = np.arange(N - 1)
    K[idx, idx + 1] = -1
    K[idx + 1, idx] = -1
    return K


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    """No quantum number for 1+1D: apply weight 1, regardless
    of qn_max (accepted only for interface uniformity)."""
    yield None, 1.0
