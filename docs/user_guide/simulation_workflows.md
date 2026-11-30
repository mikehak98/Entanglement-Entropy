# Simulation Workflows

## Single calculation

`compute_entropy` accepts these main parameters:

- `lattice`: lattice module;
- `method`: entropy-method module;
- `N`: finite lattice size, or `None` for reduced correlators;
- `n_b`: region size or coordinate array;
- `qn_max`: exclusive upper quantum-number cutoff, or `None` for single-sector lattices.

Quantum-number and lattice-size cutoffs are validated before the calculation.

## Region-size sweep

`entropy_vs_n_b(lattice, method, N, n_b_values, qn_max=None, ...)` returns a NumPy array aligned with `n_b_values`.

```python
from lattices import disk_2d
from methods import cov_matrix_methods
from utils.runner import entropy_vs_n_b

n_b = range(2, 31)
entropy = entropy_vs_n_b(
    disk_2d,
    cov_matrix_methods,
    N=150,
    n_b_values=n_b,
    qn_max=150,
)
```

## Automatic quantum-number cutoff

Set `auto_qn=True` for a quantum-number-lattice:

```python
entropy = compute_entropy(
    disk_2d,
    cov_matrix_methods,
    N=150,
    n_b=30,
    auto_qn=True,
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
)
```

The lattice must have a nontrivial quantum number. A single-sector lattice ignores the option if a cutoff is not required.

## Automatic lattice-size cutoff

Set `auto_N=True`:

```python
entropy = compute_entropy(
    chain_1d,
    cov_matrix_methods,
    N=20,
    n_b=5,
    auto_N=True,
    max_N=200,
    N_step=10,
    N_tolerance=1e-6,
    N_consecutive=2,
)
```

For `entropy_vs_n_b`, the package selects a common `N` equal to the largest size selected across the sweep.

## Manual convergence check

Use `check_N=True` to keep a manually supplied `N` but emit `RuntimeWarning` if the adjacent-difference criterion does not confirm convergence.

`auto_N` and `check_N` are mutually exclusive. `auto_N` and automatic quantum cutoffs may be combined.
