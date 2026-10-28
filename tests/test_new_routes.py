import sys, os
import numpy as np
from scipy.optimize import curve_fit
from scipy import integrate
from scipy.special import psi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods import block_decomp_method, cov_matrix_methods
from lattices import chain_1d, radial_3d, continuum_1d, closed_form_1d
import utils.runner as runner

all_ok = True


def check(label, a, b, tol=1e-6):
    diff = abs(a - b)
    ok = diff < tol
    global all_ok
    all_ok &= ok
    print(f"[{'OK' if ok else 'MISMATCH'}] {label}: original={a:.10f} refactor={b:.10f} diff={diff:.2e}")
    return ok


# ---------------------------------------------------------------------
# Route 1, new script: "Cassini d=1+1 - convergence in N.py"
# (same math as before, just re-checking against THIS script's own logic)
# ---------------------------------------------------------------------
def original_route1(N, n_b):
    K = np.zeros((N, N))
    np.fill_diagonal(K, 2)
    for i in range(N - 1):
        K[i + 1, i] = -1
        K[i, i + 1] = -1
    K_eigval, K_eigvec = np.linalg.eig(K)
    X = (1 / 2) * np.linalg.multi_dot([K_eigvec, np.linalg.inv(np.sqrt(np.diag(K_eigval))),
                                       np.linalg.inv(K_eigvec)])
    P = (1 / 2) * np.linalg.multi_dot([K_eigvec, np.sqrt(np.diag(K_eigval)),
                                       np.linalg.inv(K_eigvec)])
    P_reduced = P[0:n_b, 0:n_b]
    X_reduced = X[0:n_b, 0:n_b]
    C = np.linalg.eigvals(np.dot(X_reduced, P_reduced))
    C_EE = np.real(np.sqrt(C))
    S = np.zeros(n_b)
    for i in range(len(S)):
        if np.abs(C_EE[i]) - 0.5 < 1e-10:
            S[i] = 0
        else:
            S[i] = (C_EE[i] + 0.5) * np.log(C_EE[i] + 0.5) - (C_EE[i] - 0.5) * np.log(C_EE[i] - 0.5)
    return np.sum(np.real(S))


print("=== Route 1 (d=1+1 convergence in N) ===")
for N in [110, 120, 150]:
    for n_b in [1, 20, 50]:
        orig = original_route1(N, n_b)
        new = runner.compute_entropy(chain_1d, cov_matrix_methods, N, n_b, qn_max=None)
        check(f"N={N}, n_b={n_b}", orig, new)

print()

# ---------------------------------------------------------------------
# Cassini 3+1D final result -- validate radial_3d + cassini, small scale
# ---------------------------------------------------------------------
def original_cassini_3p1(N, n_b, m):
    K = np.zeros((N, N))
    i = np.arange(1, N)
    K[i, i] = 2 + (0.5 + m * (m + 1)) / i ** 2
    for i in range(1, N - 1):
        K[i, i + 1] = -(i + 0.5) ** 2 / (i * (i + 1))
        K[i + 1, i] = K[i, i + 1]
    K[0, 0] = 9 / 4 + m * (m + 1)

    K_eigval, K_eigvec = np.linalg.eig(K)
    X = (1 / 2) * np.linalg.multi_dot([K_eigvec, np.linalg.inv(np.sqrt(np.diag(K_eigval))),
                                       np.linalg.inv(K_eigvec)])
    P = (1 / 2) * np.linalg.multi_dot([K_eigvec, np.sqrt(np.diag(K_eigval)),
                                       np.linalg.inv(K_eigvec)])
    P_reduced = P[0:n_b, 0:n_b]
    X_reduced = X[0:n_b, 0:n_b]
    C = np.linalg.eigvals(np.dot(X_reduced, P_reduced))
    C_EE = np.real(np.sqrt(C))
    S1 = np.zeros(n_b)
    for i in range(len(S1)):
        if np.abs(C_EE[i]) - 0.5 < 1e-10:
            S1[i] = 0
        else:
            S1[i] = (C_EE[i] + 0.5) * np.log(C_EE[i] + 0.5) - (C_EE[i] - 0.5) * np.log(C_EE[i] - 0.5)
    if m > 0:
        S1 *= (2 * m + 1)
    return np.sum(np.real(S1))


print("=== Cassini 3+1D (radial_3d), single-m contribution ===")
for N in [60, 80]:
    for n_b in [2, 10, 20]:
        for m in [0, 1, 4]:
            orig = original_cassini_3p1(N, n_b, m)
            K = radial_3d.build_K(N, m)
            new = cov_matrix_methods.entropy_from_K(K, n_b) * radial_3d.degeneracy(m)
            check(f"N={N}, n_b={n_b}, m={m}", orig, new)

print()

# ---------------------------------------------------------------------
# Route 2 (continuum integral) -- small scale, matches original N=7 setup
# ---------------------------------------------------------------------
def original_route2(N, n_max):
    con = np.sqrt(2) / np.pi
    def f(i, j):
        xr = lambda k: np.sqrt(4 * np.sin(k / 2) ** 2) * np.sin(k * i) * np.sin(k * j)
        return integrate.quad(xr, -np.pi, np.pi)[0] * con
    P = np.zeros((N, N))
    for i in range(len(P)):
        for j in range(len(P)):
            P[i, j] = f(i + 1, j + 1)
    results = []
    for n_b in range(1, n_max + 1):
        P_reduced = P[0:n_b, 0:n_b]
        X = np.linalg.inv(2 * P) / 2
        X_reduced = X[0:n_b, 0:n_b]
        C = np.linalg.eigvals(np.dot(X_reduced, P_reduced))
        C_EE = np.sqrt(C)
        S1 = np.zeros(n_b)
        for i in range(len(S1)):
            if np.abs(C_EE[i]) - 0.5 < 1e-10:
                S1[i] = 0
            else:
                S1[i] = (C_EE[i] + 0.5) * np.log(C_EE[i] + 0.5) - (C_EE[i] - 0.5) * np.log(C_EE[i] - 0.5)
        results.append(np.sum(np.real(S1)))
    return np.array(results)


print("=== Route 2 (continuum_1d), N=7, n_b=1..3 (matches original script's scale) ===")
N, n_max = 7, 3
orig_vals = original_route2(N, n_max)
P_full = continuum_1d.build_full_P(N)
for idx, n_b in enumerate(range(1, n_max + 1)):
    new = cov_matrix_methods.entropy_from_full_P(P_full, n_b)
    check(f"n_b={n_b}", orig_vals[idx], new)

print()

# ---------------------------------------------------------------------
# Route 3 (closed form) -- fast, run at full original scale n_max=30
# ---------------------------------------------------------------------
def original_route3(n_max):
    con = 1 / (4 * np.pi)
    def f(i, j):
        return con * (psi(0.5 - i - j) + psi(0.5 + i + j) - psi(0.5 + i - j) - psi(0.5 - i + j))
    def g(i, j):
        return -(4 * i * j) / (np.pi * (2 * (i ** 4 + j ** 4) - (i ** 2 + j ** 2) - 4 * i ** 2 * j ** 2 + 1 / 8))
    results = []
    for n_b in range(1, n_max):
        P_reduced = np.zeros((n_b, n_b))
        for i in range(n_b):
            for j in range(n_b):
                P_reduced[i, j] = f(i + 1, j + 1)
        X_reduced = np.zeros((n_b, n_b))
        for i in range(n_b):
            for j in range(n_b):
                X_reduced[i, j] = g(i + 1, j + 1)
        C = np.linalg.eigvals(np.dot(X_reduced, P_reduced))
        C_EE = np.sqrt(C)
        S = np.zeros(n_b)
        for i in range(len(S)):
            if np.abs(C_EE[i]) - 0.5 < 1e-10:
                S[i] = 0
            else:
                S[i] = (C_EE[i] + 0.5) * np.log(C_EE[i] + 0.5) - (C_EE[i] - 0.5) * np.log(C_EE[i] - 0.5)
        results.append(np.sum(np.real(S)))
    return np.array(results)


print("=== Route 3 (closed_form_1d), n_b=1..29 ===")
n_max = 30
orig_vals = original_route3(n_max)
for idx, n_b in enumerate(range(1, n_max)):
    X_r, P_r = closed_form_1d.build_reduced_XP(n_b)
    new = cov_matrix_methods.entropy_from_reduced_XP(X_r, P_r)
    check(f"n_b={n_b}", orig_vals[idx], new, tol=1e-4)

print()

# ---------------------------------------------------------------------
# Srednicki on a reduced_XP lattice should raise a clear error
# ---------------------------------------------------------------------
print("=== Srednicki on closed_form_1d (route 3) should raise NotImplementedError ===")
try:
    runner.compute_entropy(closed_form_1d, block_decomp_method, N=None, n_b=5, qn_max=None)
    print("[MISMATCH] expected NotImplementedError, got a result instead")
    all_ok = False
except NotImplementedError as e:
    print(f"[OK] raised as expected: {e}")

print()
print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
