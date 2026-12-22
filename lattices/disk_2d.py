# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
2+1D radial lattice: K depends on the angular momentum quantum number m; 
the m and -m sectors are identical, so m > 0 contributes with weight 2, 
m = 0 with weight 1. The derivation of the coupling matrix is found in [...].
"""

import numpy as np

KIND = 'K'  # this lattice provides a coupling matrix K


def build_K(N, qn):
    m = qn
    K = np.zeros((N, N))

    i = np.arange(1, N)
    K[i, i] = 2 + m ** 2 / i ** 2
    K[0, 0] = 1.5 + m ** 2

    idx = np.arange(N - 1)
    off = -(idx + 1.5) / np.sqrt((idx + 1) * (idx + 2))
    K[idx, idx + 1] = off
    K[idx + 1, idx] = off

    return K


def degeneracy(qn):
    """m = 0 has weight 1; m > 0 has weight 2 (the +m/-m sectors coincide)."""
    return 1.0 if qn == 0 else 2.0


def quantum_numbers(qn_max):
    """m in [0, qn_max-1], with the m>0 modes doubling because of +/-m degeneracy."""
    for m in range(qn_max):
        yield m, degeneracy(m)
