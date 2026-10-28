import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")  # headless, just checking it runs and producing correct numbers

from methods import cov_matrix_methods
from lattices import disk_2d
import utils.runner as runner
import utils.convergence as convergence
import utils.presentation as presentation


# ---------------------------------------------------------------------
# Reference: original "Cassini d=2+1 convergence in N and m" logic,
# reduced in scale, wrapped as a function returning the same dict shape
# runner.convergence_in_N produces.
# ---------------------------------------------------------------------
def original_convergence_in_N(N_range, n_b_values, m_max):
    EE1_dict = {}
    for N in N_range:
        K = np.zeros((N, N))
        for n_b in n_b_values:
            EE_m = np.zeros(m_max)
            for m in range(0, m_max):
                i = np.arange(1, N)
                K[i, i] = 2 + m**2 / (i**2)
                K[0, 0] = 3 / 2 + m**2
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
                    if np.abs(C_EE[i]) - 0.5 < 1e-10:
                        S1[i] = 0
                    else:
                        S1[i] = (C_EE[i] + 0.5) * np.log(C_EE[i] + 0.5) - (C_EE[i] - 0.5) * np.log(C_EE[i] - 0.5)
                if m > 0:
                    S1 *= 2
                EE_m[m] = np.sum(np.real(S1))
            EE1_dict.setdefault(N, {})[n_b] = np.sum(EE_m)
    return EE1_dict


# small scale for speed -- we already validated per-K numerics earlier;
# this test is about the summation/aggregation and plotting layer.
N_range = range(80, 85)
n_b_values = [1, 5, 10]
m_max = 15

print("=== Checking convergence.convergence_in_N against original aggregation logic ===")
orig = original_convergence_in_N(N_range, n_b_values, m_max)
new = convergence.convergence_in_N(disk_2d, cov_matrix_methods, N_range, n_b_values, m_max)

all_ok = True
for N in N_range:
    for n_b in n_b_values:
        a, b = orig[N][n_b], new[N][n_b]
        diff = abs(a - b)
        ok = diff < 1e-8
        all_ok &= ok
        print(f"[{'OK' if ok else 'MISMATCH'}] N={N}, n_b={n_b}: orig={a:.10f} new={b:.10f} diff={diff:.2e}")

print()
print("=== Checking convergence.convergence_in_qn (per-mode decay check) runs and looks sane ===")
qn_range = range(0, 20)
conv_qn = convergence.convergence_in_qn(disk_2d, cov_matrix_methods, 90, n_b_values, qn_range)
# sanity: contributions should trend toward 0 as m grows (for a massive-mode cutoff check)
last_vals = {n_b: conv_qn[qn_range[-1]][n_b] for n_b in n_b_values}
first_vals = {n_b: conv_qn[0][n_b] for n_b in n_b_values}
print("first m contribution:", first_vals)
print("last m contribution:", last_vals)
decaying = all(last_vals[n_b] < first_vals[n_b] for n_b in n_b_values)
print("Contributions decaying by top of range:", decaying)
all_ok &= decaying

print()
print("=== Checking convergence.suggest_N_cutoff / suggest_qn_cutoff ===")
N_cutoff, N_cutoff_per_nb = convergence.suggest_N_cutoff(new, N_range, n_b_values, epsilon=1e-3)
print("Suggested N cutoff:", N_cutoff, "(per n_b:", N_cutoff_per_nb, ")")
# the disk_2d S(N) values here are already essentially flat over this tiny
# N_range (80..85), so a cutoff should be found well within range, not None
all_ok &= (N_cutoff is not None)

qn_cutoff, qn_cutoff_per_nb = convergence.suggest_qn_cutoff(conv_qn, qn_range, n_b_values, epsilon=1e-3)
print("Suggested qn (m) cutoff:", qn_cutoff, "(per n_b:", qn_cutoff_per_nb, ")")
# n_b=1's per-mode contribution drops below 1e-3 within this small qn_range (by m=7);
# n_b=5 and n_b=10 need a larger qn_range than 0..20 to reach that same threshold
# (expected -- the original script uses m_max=200, much larger than this test's range).
# The overall (most-conservative) cutoff should therefore correctly be None here,
# while the per-n_b breakdown should show n_b=1 converging and the others not yet.
all_ok &= (qn_cutoff_per_nb[1] == 7)
all_ok &= (qn_cutoff_per_nb[5] is None and qn_cutoff_per_nb[10] is None)
all_ok &= (qn_cutoff is None)

# a much tighter epsilon than the sequence ever achieves should correctly report "not converged"
no_cutoff, _ = convergence.suggest_N_cutoff(new, N_range, n_b_values, epsilon=1e-300)
print("Impossible-epsilon N cutoff (expect None):", no_cutoff)
all_ok &= (no_cutoff is None)

print()
print("=== Checking runner.entropy_vs_n_b + presentation.plot_final_result (fit) ===")
n_b_range = range(1, 12)
S_vals = runner.entropy_vs_n_b(disk_2d, cov_matrix_methods, 90, n_b_range, qn_max=15)
print("S(n_b):", S_vals)
fig, axs, popt = presentation.plot_final_result(list(n_b_range), S_vals, fit=True)
fig.savefig("/home/claude/eent/tests/_final_result_test.png")
print("Fit params (a, b, c):", popt)
all_ok &= (popt is not None)

print()
print("=== Checking presentation.plot_convergence_pair runs (with cutoff markers) ===")
fig2, axs2 = presentation.plot_convergence_pair(
    new, N_range, n_b_values,
    conv_qn, qn_range, n_b_values,
    N_label='N', qn_label='m',
    N_cutoff=N_cutoff, qn_cutoff=qn_cutoff
)
fig2.savefig("/home/claude/eent/tests/_convergence_pair_test.png")
print("Saved convergence_pair figure OK")

print()
print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
