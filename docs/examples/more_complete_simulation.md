# Complete Multi-Sector Simulation

This example combines a radial 2D lattice, two entropy methods, and quantum-number-convergence checking.

```python
from lattices import disk_2d
from methods import block_decomp_method, cov_matrix_methods
from utils.convergence import convergence_in_qn, suggest_qn_cutoff
from utils.runner import compute_entropy

N = 100
n_b = 20
qn_range = range(80)

cutoffs = []
for method in (cov_matrix_methods, block_decomp_method):
    contributions = convergence_in_qn(
        disk_2d, method, N, [n_b], qn_range
    )
    cutoff, per_n_b = suggest_qn_cutoff(
        contributions,
        qn_range,
        [n_b],
        epsilon=1e-6,
        consecutive=3,
    )
    if cutoff is None:
        raise RuntimeError(f"No cutoff found: {per_n_b}")
    cutoffs.append(cutoff + 1)

qn_max = max(cutoffs)
print("Using qn_max =", qn_max)

for method in (cov_matrix_methods, block_decomp_method):
    entropy = compute_entropy(
        disk_2d,
        method,
        N=N,
        n_b=n_b,
        qn_max=qn_max,
    )
    print(method.__name__, entropy)
```

The convergence criterion is only empirical. The two method results should also be compared directly to detect implementation or numerical issues.
