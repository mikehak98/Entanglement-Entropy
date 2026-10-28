import sys, os
import numpy as np
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods import block_decomp_method, cov_matrix_methods
from lattices import square_lattice_2d
import utils.runner as runner

all_ok = True


def check(label, a, b, tol=1e-6):
    diff = abs(a - b)
    ok = diff < tol
    global all_ok
    all_ok &= ok
    print(f"[{'OK' if ok else 'MISMATCH'}] {label}: a={a:.10f} b={b:.10f} diff={diff:.2e}")
    return ok


# ---------------------------------------------------------------------
# Faithful re-implementations of your uploaded test_X_square.py /
# test_P_square.py, unchanged, as reference.
# ---------------------------------------------------------------------
def original_build_P(N, n_quad=200, m=0.0):
    nodes, weights = leggauss(n_quad)
    x = np.pi * nodes
    w = np.pi * weights
    indices = np.arange(N)
    C = np.cos(np.outer(indices, x))
    A = np.sqrt(2 * (1 - np.cos(x[:, None])) + 2 * (1 - np.cos(x[None, :])) + m ** 2)
    K = A * w[:, None] * w[None, :]
    return (C @ K @ C.T) / (8 * np.pi ** 2)


def original_build_X(N, n_quad=200, m=0.0):
    nodes, weights = leggauss(n_quad)
    x = np.pi * nodes
    w = np.pi * weights
    indices = np.arange(N)
    C = np.cos(np.outer(indices, x))
    denom = np.sqrt(2 * (1 - np.cos(x[:, None])) + 2 * (1 - np.cos(x[None, :])) + m ** 2)
    K = w[:, None] * w[None, :] / denom
    return (C @ K @ C.T) / (8 * np.pi ** 2)


print("=== compute_tables vs original test_X_square.py / test_P_square.py ===")
N = 10
P_orig = original_build_P(N, n_quad=600, m=0.0)
X_orig = original_build_X(N, n_quad=400, m=0.0)
X_new, P_new = square_lattice_2d.compute_tables(N, n_quad=600, m=0.0)
# compare P at matching n_quad exactly; X at a slightly different n_quad
# (400 vs 600) should still agree closely since both are converged
X_new_400, _ = square_lattice_2d.compute_tables(N, n_quad=400, m=0.0)

for i in range(N):
    check(f"P[0,{i}] (n_quad=600)", P_orig[0, i], P_new[0, i])
for i in range(N):
    check(f"X[0,{i}] (n_quad=400)", X_orig[0, i], X_new_400[0, i], tol=1e-5)

print()
print("=== Sanity: tables are symmetric (X[i,j]=X[j,i], P[i,j]=P[j,i]) ===")
check("X symmetry (max abs diff)", 0.0, np.max(np.abs(X_new - X_new.T)), tol=1e-10)
check("P symmetry (max abs diff)", 0.0, np.max(np.abs(P_new - P_new.T)), tol=1e-10)

print()
print("=== INFORMATIONAL ONLY: full pipeline vs the old notebook's printed entro[] values ===")
print("(not a pass/fail check -- the notebook's X200.dat/P200.dat were external files")
print(" built by unknown/unavailable tooling; test_X_square.py/test_P_square.py are now")
print(" the authoritative table construction, already validated exactly above)")
# From EE_calculation_square_lattice.nb's Output cell:
# entro = {0.21586226575166126, 0.49721914466122313, 0.7888405442762186, ...}
# for r = 1, 2, 3, ... (squarelat[r] side length r)
notebook_entro = [
    0.21586226575166126, 0.49721914466122313, 0.7888405442762186,
    1.0853051929817847, 1.3846399030284233,
]

N_table = 12  # big enough to cover separations needed for r up to 5
X_table, P_table = square_lattice_2d.use_computed_tables(N_table, n_quad=500, m=0.0)

for r, expected in enumerate(notebook_entro, start=1):
    region = square_lattice_2d.square_region(r)
    S = runner.compute_entropy(square_lattice_2d, cov_matrix_methods, N=None, n_b=region, qn_max=None)
    diff = abs(S - expected)
    print(f"  square r={r} (n_points={r*r}): notebook={expected:.10f} new={S:.10f} diff={diff:.2e}")

print()
print("=== square_region / disk_region basic sanity ===")
check("square_region(5) point count", 25, len(square_lattice_2d.square_region(5)))
check("square_region(5) x range", 4, square_lattice_2d.square_region(5)[:, 0].max())
disk5 = square_lattice_2d.disk_region(5)
manual_count = sum(1 for i in range(-5, 6) for j in range(-5, 6) if i**2 + j**2 <= 25)
check("disk_region(5) point count vs brute force", manual_count, len(disk5))
check("disk_region(5) contains origin", 1, int(any((disk5[:, 0] == 0) & (disk5[:, 1] == 0))))

print()
print("=== Srednicki on square_lattice_2d should raise NotImplementedError ===")
try:
    runner.compute_entropy(square_lattice_2d, block_decomp_method, N=None, n_b=square_lattice_2d.square_region(2), qn_max=None)
    print("[MISMATCH] expected NotImplementedError")
    all_ok = False
except NotImplementedError as e:
    print(f"[OK] raised as expected: {e}")

print()
print("=== set_tables raises a clear error before it's called ===")
square_lattice_2d._X_TABLE = None
square_lattice_2d._P_TABLE = None
try:
    square_lattice_2d.build_reduced_XP(square_lattice_2d.square_region(1))
    print("[MISMATCH] expected RuntimeError")
    all_ok = False
except RuntimeError as e:
    print(f"[OK] raised as expected: {e}")

print()
print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
