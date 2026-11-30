# Quickstart

The following example calculates one entropy value for a finite 1D chain using the covariance-matrix method.

```python
from lattices import chain_1d
from methods import cov_matrix_methods
from utils.runner import compute_entropy

entropy = compute_entropy(
    lattice=chain_1d,
    method=cov_matrix_methods,
    N=100,
    n_b=10,
    qn_max=None,
)

print(entropy)
```

`chain_1d` has no additional quantum-number sector, so `qn_max=None` is correct. `N=100` creates a 100-site coupling matrix, and `n_b=10` restricts the entropy calculation to the first ten sites.

For an entropy-versus-region-size sweep:

```python
from lattices import chain_1d
from methods import cov_matrix_methods
from utils.runner import entropy_vs_n_b

n_b_values = range(2, 21)
entropies = entropy_vs_n_b(
    chain_1d,
    cov_matrix_methods,
    N=100,
    n_b_values=n_b_values,
)

for n_b, entropy in zip(n_b_values, entropies):
    print(n_b, entropy)
```
