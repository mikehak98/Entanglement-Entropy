# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Covariance-matrix method for the vacuum entanglement entropy of a 
free scalar field, as derived in [1] and [2], and reviewed in [3].

The ground-state position/momentum correlators (or: covariance matrices) 
of a discretized free scalar field can be demonstrated [1,2,3] to be

    X = (1/2) K^{-1/2}
    P = (1/2) K^{1/2}.

For a Gaussian state, the reduced density matrix on any subset A of the
oscillators is completely determined by the covariance matrices restricted
to A. The symplectic eigenvalues of X_{A} and P_{A} then give the entanglement 
entropy via the standard single-mode formula.

This module provides a numerical implementation to compute the entropy 
contribution either from K or P directly. Summing over quantum numbers 
and applying degeneracy weights (e.g. doubling for m > 0, or (2l+1) in 3D) 
is implemented by the runner.

[1] H. Casini and M. Huerta, "Entanglement entropy in free quantum field
    theory," J. Phys. A 42, 504007 (2009).

[2] H. Casini, C. D. Fosco, and M. Huerta, "Entanglement and alpha entropies 
    for a massive Dirac field in two dimensions," J. Stat. Mech. 0507, P07007 (2005).

[3] Hakvoort, Mike. "Entanglement Entropy of analogue Black Holes." (2024).
"""

import numpy as np


def entropy_from_reduced_XP(X_reduced, P_reduced, threshold=1e-10):
    """
    This function takes the position/momentum covariance blocks
    restricted to the entanglement region (X_reduced, P_reduced) 
    and returns the entanglement entropy via the sympletic 
    eigenvalues of X_reduced @ P_reduced.

    All lattice constructions that can only produce X_reduced/P_reduced 
    directly (e.g. a closed-form continuum result) call this particular 
    method.

    Parameters
    ----------
    X_reduced, P_reduced : (n_b, n_b) ndarray
    threshold : float
        Symplectic eigenvalues within this distance (=1/2) are treated as
        exactly 1/2 (i.e. zero entropy contribution), to avoid log(0) from
        numerical noise right at the entangling surface.

    Returns
    -------
    float
    """
    n_b = X_reduced.shape[0]
    C = np.linalg.eigvals(X_reduced @ P_reduced)
    C_EE = np.real(np.sqrt(C.astype(complex)))

    S = np.zeros(n_b)
    near_half = np.abs(C_EE) - 0.5 < threshold
    c = C_EE[~near_half]
    S[~near_half] = (c + 0.5) * np.log(c + 0.5) - (c - 0.5) * np.log(c - 0.5)

    return float(np.sum(S))


def entropy_from_full_XP(X_full, P_full, n_b, threshold=1e-10):
    """In case a lattice construction produces the full-lattice covariance
    matrices X, P, this function restricts them to the first n_b sites and computes
    the entanglement entropy S."""
    return entropy_from_reduced_XP(X_full[:n_b, :n_b], P_full[:n_b, :n_b], threshold)


def entropy_from_K(K, n_b, threshold=1e-10):
    """
    This function takes the full-lattice coupling matrix K and computes the
    position/momentum correlators via X = (1/2)K^{-1/2}, P = (1/2)K^{1/2}, 
    then passes the matrices to entropy_from_full_XP, which restricts it to 
    the entangling region.

    Parameters
    ----------
    K : (N, N) ndarray
        Symmetric coupling matrix of the lattice.
    n_b : int
        Size of the entangling region (first n_b lattice sites).
    threshold : float
        See entropy_from_reduced_XP.

    Returns
    -------
    float
    """
    # K is symmetric -> eigh (real eigenvalues, orthogonal eigvec: V^{-1} = V^T)
    eigval, eigvec = np.linalg.eigh(K)

    sqrt_eigval = np.sqrt(eigval)
    X = 0.5 * (eigvec * (1.0 / sqrt_eigval)) @ eigvec.T   # (1/2) K^{-1/2}
    P = 0.5 * (eigvec * sqrt_eigval) @ eigvec.T            # (1/2) K^{1/2}

    return entropy_from_full_XP(X, P, n_b, threshold)


def entropy_from_full_P(P_full, n_b, threshold=1e-10):
    """
    For certain lattice constructions the full-lattice momentum
    correlator P can be derived directly (e.g. via a continuum 
    dispersion-relation integral, rather than diagonalizing a finite K). 
    X is recovered from the exact ground-state relation X = (1/4) P^{-1}, 
    valid because X and P commute (both are functions of the same underlying 
    K in the construction this P approximates).
    """
    X_full = 0.25 * np.linalg.inv(P_full)
    return entropy_from_full_XP(X_full, P_full, n_b, threshold)
