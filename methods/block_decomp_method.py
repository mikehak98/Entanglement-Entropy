"""
Srednicki / Bombelli-Koh-Lee-Sorkin block-decomposition method for the
vacuum entanglement entropy of a Gaussian state on a lattice.

Given the coupling matrix K, form Omega = sqrt(K) (the matrix of ground
state wavefunction couplings), split it into blocks for the region (A),
the region-complement cross terms (B), and the complement (C), then reduce
via a Schur-complement-like construction (Beta, Gamma) down to a set of
mode occupations xi_i, and apply the single-mode entropy formula.

This module computes the entropy contribution of a SINGLE coupling matrix K
(i.e. for one fixed value of any additional quantum number such as angular
momentum m or l). Summing over quantum numbers and applying degeneracy
weights is the caller's/runner's responsibility.
"""

import numpy as np


def entropy_from_Omega(Omega, n_b):
    """
    The core computation: given the FULL-lattice Omega = sqrt(K) matrix
    (size N x N, N >= n_b), block-decompose it into region/complement
    pieces and return the entanglement entropy.


    Unlike methods.cassini, this method fundamentally needs the full
    system -- it explicitly traces out the complement (sites n_b..N) via
    the Beta/Gamma Schur-complement-like construction. There is therefore
    no "entropy_from_reduced_XP" analogue here: a lattice construction
    that only ever produces the entangling region directly, with no
    complement (e.g. an exact continuum/closed-form result), cannot be
    used with this method. Calling code should check for a complement
    before dispatching here.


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

def _split_blocks(Omega, n_b):
    """Region (A), cross (B), and complement (C) blocks of Omega."""
    A = Omega[:n_b, :n_b]
    B = Omega[:n_b, n_b:]
    C = Omega[n_b:, n_b:]
    return A, B, C


def _beta_gamma(A, B, C):

    """Schur-complement-like reduction that traces out the complement."""
    
    Beta = 0.5 * (B.T @ np.linalg.inv(A) @ B)
    Gamma = C - Beta  # symmetric, since A, B^T A^-1 B, and C are all symmetric
    return Beta, Gamma


def _whitened_beta(Beta, Gamma):

    """Beta' = Gamma^(-1/2) Beta Gamma^(-1/2), computed in Gamma's eigenbasis."""

    eigval, eigvec = np.linalg.eigh(Gamma)
    V = eigvec.T  # = inv(eigvec), since Gamma is symmetric
    scale = 1.0 / np.sqrt(eigval)
    return (scale[:, None] * (V @ Beta @ V.T)) * scale[None, :]


def _mode_entropies(BetaPrime):

    """Per-mode entropies from the eigenvalues of Beta'."""

    beta_i = np.real(np.linalg.eigvals(BetaPrime))
    xi = np.real(beta_i / (1 + np.sqrt(1 - beta_i ** 2 + 0j)))

    S = np.zeros_like(xi)
    positive = xi > 0
    x = xi[positive]
    S[positive] = -np.log(1 - x) - x * np.log(x) / (1 - x)
    return S


def entropy_from_K(K, n_b):

    """'Option 1': derive Omega = sqrt(K) from the coupling matrix K, then
    hand off to entropy_from_Omega."""

    eigval, eigvec = np.linalg.eigh(K)
    sqrt_eigval = np.sqrt(eigval)
    Omega = (eigvec * sqrt_eigval) @ eigvec.T  # sqrt(K), symmetric
    return entropy_from_Omega(Omega, n_b)


def entropy_from_full_P(P_full, n_b):

    """'Option 2': the lattice provides the full-lattice momentum
    correlator P directly. Omega = 2P (since P = (1/2)K^{1/2} = (1/2)Omega
    in the construction this generalizes), so Omega is recovered without
    ever building K."""

    Omega = 2.0 * P_full
    return entropy_from_Omega(Omega, n_b)
