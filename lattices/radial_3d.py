# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
3+1D radial lattice: K depends on the angular momentum quantum number l, 
with degeneracy (2l+1) from the 3D spherical harmonics. The derivation of
the coupling matrix is found in [...].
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
    """Returns the angular momentum quantum numbers l in [0, qn_max-1], with
    degenracy (2l+1) for each l."""
    for l in range(qn_max):
        yield l, degeneracy(l)
