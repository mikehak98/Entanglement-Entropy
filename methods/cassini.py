"""
Casini-Huerta ("Cassini") covariance-matrix method for the vacuum
entanglement entropy of a Gaussian state on a lattice.

Given the coupling matrix K of a chain of coupled harmonic oscillators
(the discretized wave equation for a free scalar field), the ground-state
position/momentum covariance matrices are

    X = (1/2) K^{-1/2}
    P = (1/2) K^{1/2}

For a Gaussian state, the reduced density matrix on any subset A of the
oscillators is completely determined by the covariance matrices restricted
to A (no partial trace / Schur complement needed -- this is the standard
result that makes this method so cheap). The symplectic eigenvalues of
X_A P_A then give the entanglement entropy via the standard single-mode
formula.

This module computes the entropy contribution of a SINGLE coupling matrix K
(i.e. for one fixed value of any additional quantum number such as angular
momentum m or l). Summing over quantum numbers and applying degeneracy
weights (e.g. doubling for m > 0, or (2l+1) in 3D) is the caller's/runner's
responsibility -- it depends on the geometry, not the method.
"""

import numpy as np


def entropy_from_reduced_XP(X_reduced, P_reduced, threshold=1e-10):
    """
    The core computation: given the region's position/momentum covariance
    blocks (already restricted to the n_b sites of the entangling region),
    return the entanglement entropy via the symplectic eigenvalues of
    X_reduced @ P_reduced.

    This is the one piece of physics/math every other entry point in this
    module reduces to. A lattice construction that can only ever produce
    X_reduced/P_reduced directly (no notion of a larger system with a
    complement -- e.g. a closed-form continuum result) calls this directly.

    Parameters
    ----------
    X_reduced, P_reduced : (n_b, n_b) ndarray
    threshold : float
        Symplectic eigenvalues within this distance of 1/2 are treated as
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
    """Restrict full-lattice X, P to the first n_b sites and compute S.
    Used by any construction that has already produced the full-lattice
    covariance matrices, whatever route it took to get there."""
    return entropy_from_reduced_XP(X_full[:n_b, :n_b], P_full[:n_b, :n_b], threshold)


def entropy_from_K(K, n_b, threshold=1e-10):
    """
    'Route 1': derive the full-lattice covariance matrices from a coupling
    matrix K via X = (1/2)K^{-1/2}, P = (1/2)K^{1/2}, then hand off to
    entropy_from_full_XP.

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
    'Route 2': the lattice provides only the full-lattice momentum
    correlator P (e.g. via a continuum dispersion-relation integral,
    rather than diagonalizing a finite K). X is recovered from the exact
    ground-state relation X = (1/4) P^{-1}, valid because X and P commute
    (both are functions of the same underlying K in the construction this
    P approximates).
    """
    X_full = 0.25 * np.linalg.inv(P_full)
    return entropy_from_full_XP(X_full, P_full, n_b, threshold)
