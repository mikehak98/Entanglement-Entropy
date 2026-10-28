"""
Validates the refactored methods/lattices modules against:
  1. Faithful re-implementations of the ORIGINAL scripts (unchanged math,
     just wrapped in a function), for both Srednicki (1+1D) and Cassini (2+1D).
  2. A cross-check: build the same K matrix, compute S via Cassini and via
     Srednicki, and confirm they agree (as they should, since for a
     Gaussian state both are exact routes to the same reduced density
     matrix entropy).
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods import block_decomp_method, cov_matrix_methods
from lattices import chain_1d, disk_2d, radial_3d


# ---------------------------------------------------------------------
# 1. Original Srednicki 1+1D script, wrapped verbatim as a function
# ---------------------------------------------------------------------
def original_srednicki_1p1(N, n_b):
    K = np.zeros((N, N))
    np.fill_diagonal(K, 2)
    for i in range(N - 1):
        K[i + 1, i] = -1
        K[i, i + 1] = -1

    eigval, eigvec = np.linalg.eig(K)
    KD = np.diag(eigval)
    U = np.linalg.inv(eigvec)

    KD_sq = np.sqrt(KD)
    Omega = np.dot(np.transpose(U), np.dot(KD_sq, U))

    A = Omega[0:n_b, 0:n_b]
    B = Omega[0:n_b, n_b:N]
    C = Omega[n_b:N, n_b:N]

    Beta = (1 / 2) * np.linalg.multi_dot([np.transpose(B), np.linalg.inv(A), B])
    Gamma = C - Beta

    eigvalG, eigvecG = np.linalg.eig(Gamma)
    GammaD = np.diag(eigvalG)
    V = np.linalg.inv(eigvecG)

    GammaD_sqin = np.linalg.inv(np.sqrt(GammaD))
    BetaPrime = np.linalg.multi_dot([GammaD_sqin, V, Beta, np.transpose(V), GammaD_sqin])

    BetaPrime_i = np.linalg.eigvals(BetaPrime)
    xi_i = np.real(BetaPrime_i / (1 + np.sqrt(1 - BetaPrime_i ** 2)))

    S_i = np.zeros(len(xi_i))
    for i in range(len(S_i)):
        if xi_i[i] > 0:
            S_i[i] = -np.log(1 - xi_i[i]) - xi_i[i] * np.log(xi_i[i]) / (1 - xi_i[i])
        else:
            S_i[i] = 0

    return np.sum(S_i)


# ---------------------------------------------------------------------
# 2. Original Cassini 2+1D script (single-mode contribution), wrapped
# ---------------------------------------------------------------------
def original_cassini_2p1_single_m(N, n_b, m):
    K = np.zeros((N, N))
    i = np.arange(1, N)
    K[i, i] = 2 + m ** 2 / (i ** 2)
    K[0, 0] = 3 / 2 + m ** 2
    for i in range(N - 1):
        K[i, i + 1] = -(i + 1.5) / np.sqrt((i + 1) * (i + 2))
        K[i + 1, i] = -(i + 1.5) / np.sqrt((i + 1) * (i + 2))

    K_eigval, K_eigvec = np.linalg.eig(K)

    X = (1 / 2) * np.linalg.multi_dot([K_eigvec, np.linalg.inv(np.sqrt(np.diag(K_eigval))),
                                        np.linalg.inv(K_eigvec)])
    P = (1 / 2) * np.linalg.multi_dot([K_eigvec, np.sqrt(np.diag(K_eigval)),
                                        np.linalg.inv(K_eigvec)])

    P_reduced = P[:n_b, :n_b]
    X_reduced = X[:n_b, :n_b]

    C = np.linalg.eigvals(np.dot(X_reduced, P_reduced))
    C_EE = np.real(np.sqrt(C))

    S1 = np.zeros(n_b)
    for i in range(len(S1)):
        if np.abs(C_EE[i]) - 0.5 < 10 ** (-10):
            S1[i] = 0
        else:
            S1[i] = (C_EE[i] + 0.5) * np.log(C_EE[i] + 0.5) - (C_EE[i] - 0.5) * np.log(C_EE[i] - 0.5)

    if m > 0:
        S1 *= 2

    return np.sum(np.real(S1))


# ---------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------
def check(label, a, b, tol=1e-6):
    diff = abs(a - b)
    status = "OK" if diff < tol else "MISMATCH"
    print(f"[{status}] {label}: original={a:.10f}  refactor={b:.10f}  diff={diff:.2e}")
    return diff < tol


all_ok = True

print("=== Srednicki 1+1D: original vs refactor (methods.srednicki + lattices.chain_1d) ===")
for N in [10, 15, 20]:
    for n_b in [1, 3, N // 2]:
        orig = original_srednicki_1p1(N, n_b)
        K = chain_1d.build_K(N)
        new = block_decomp_method.entropy_from_K(K, n_b)
        all_ok &= check(f"N={N}, n_b={n_b}", orig, new)

print()
print("=== Cassini 2+1D (single m): original vs refactor (methods.cassini + lattices.disk_2d) ===")
for N in [90, 100]:
    for n_b in [1, 10, 25]:
        for m in [0, 1, 5]:
            orig = original_cassini_2p1_single_m(N, n_b, m)
            K = disk_2d.build_K(N, m)
            new = cov_matrix_methods.entropy_from_K(K, n_b)
            new_weighted = new * (1.0 if m == 0 else 2.0)  # match original's m>0 doubling
            all_ok &= check(f"N={N}, n_b={n_b}, m={m}", orig, new_weighted)

print()
print("=== Cross-check: same K, Cassini method vs Srednicki method (should agree) ===")
for N, n_b, m in [(60, 10, 0), (60, 10, 3), (80, 20, 7)]:
    K = disk_2d.build_K(N, m)
    s_cassini = cov_matrix_methods.entropy_from_K(K, n_b)
    s_srednicki = block_decomp_method.entropy_from_K(K, n_b)
    all_ok &= check(f"disk_2d N={N}, n_b={n_b}, m={m}", s_cassini, s_srednicki)

for N, n_b in [(30, 5), (40, 12)]:
    K = chain_1d.build_K(N)
    s_cassini = cov_matrix_methods.entropy_from_K(K, n_b)
    s_srednicki = block_decomp_method.entropy_from_K(K, n_b)
    all_ok &= check(f"chain_1d N={N}, n_b={n_b}", s_cassini, s_srednicki)

for N, n_b, l in [(30, 5, 0), (30, 5, 4)]:
    K = radial_3d.build_K(N, l)
    s_cassini = cov_matrix_methods.entropy_from_K(K, n_b)
    s_srednicki = block_decomp_method.entropy_from_K(K, n_b)
    all_ok &= check(f"radial_3d N={N}, n_b={n_b}, l={l}", s_cassini, s_srednicki)

print()
print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED -- see MISMATCH lines above")
