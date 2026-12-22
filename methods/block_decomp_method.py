# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Block-decomposition method for the vacuum entanglement entropy of a 
free scalar field, first derived in Srednicki (1993) and Bombelli et 
al. (1986).

Given the coupling matrix K, form Omega = sqrt(K) (the matrix of ground
state wavefunction couplings), split it into blocks for the entangling 
region (A), the region-complement cross terms (B), and the complement (C), 
then reduce via a Schur-complement-like construction down to a set of mode 
occupations xi_i, and apply the single-mode entropy formula (see listed papers).

Summing over quantum numbers and applying degeneracy weights happens through
the runner.
"""

import numpy as np
from methods.helpers import _split_blocks, _beta_gamma, _whitened_beta, _mode_entropies


def entropy_from_Omega(Omega, n_b):
    """
    This function takes the full-latice Omega = sqrt(K) matrix
    (size N x N, N >= n_b), block-decomposes it into region/complement
    pieces and returns the entanglement entropy. It explicitly traces 
    out the complement (sites [n_b+1,N]) via a Schur-complement-like
    construction (Beta/Gamma) and then computes the mode occupations 
    xi_i and applies the single-mode entropy formula, subsequently 
    summing it.

    Parameters
    ----------
    Omega : (N, N) ndarray
        sqrt(K), the full-lattice ground-state coupling matrix.
    n_b : int
        Size of the entangling region (first n_b lattice sites).

    Returns
    -------
    float
    """
    A, B, C = _split_blocks(Omega, n_b)
    Beta, Gamma = _beta_gamma(A, B, C)
    BetaPrime = _whitened_beta(Beta, Gamma)

    return float(np.sum(_mode_entropies(BetaPrime)))


def entropy_from_K(K, n_b):
    """Obtains Omega = sqrt(K) from the coupling matrix K, then
    passes it to entropy_from_Omega."""
    eigval, eigvec = np.linalg.eigh(K)
    sqrt_eigval = np.sqrt(eigval)
    Omega = (eigvec * sqrt_eigval) @ eigvec.T  # sqrt(K), symmetric
    return entropy_from_Omega(Omega, n_b)


def entropy_from_full_P(P_full, n_b):
    """This function can be used when the lattice provides the full-lattice 
    momentum correlator P directly. Through inverting P = (1/2)K^{1/2} = (1/2)Omega,
    Omega is recovered without explicitly building K."""
    Omega = 2.0 * P_full
    return entropy_from_Omega(Omega, n_b)
