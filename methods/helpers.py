# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Helper functions for the block-decomposition method.
"""

import numpy as np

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
    beta_i = np.real(np.linalg.eigvals(BetaPrime)) # eigvals of Beta' are real, but numerical
                                                   # noise can produce a small imaginary part
    #xi = np.real(beta_i / (1 + np.sqrt(1 - beta_i ** 2 + 0j))) 
    xi = np.real(beta_i / (1 + np.sqrt(1 - beta_i ** 2)))

    S = np.zeros_like(xi)
    positive = xi > 0
    x = xi[positive]
    S[positive] = -np.log(1 - x) - x * np.log(x) / (1 - x)
    return S