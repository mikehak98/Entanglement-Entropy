# Runner API

## `compute_entropy`

```python
compute_entropy(
    lattice,
    method,
    N=None,
    n_b=None,
    qn_max=None,
    *,
    auto_qn=False,
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
    auto_N=False,
    check_N=False,
    N_tolerance=1e-6,
    max_N=None,
    N_step=10,
    N_consecutive=2,
)
```

Returns the total entanglement entropy as a `float`.

Raises `ValueError` for missing `n_b`, conflicting cutoff options, quantum-number cutoffs on sectors that require an explicit cutoff, or invalid convergence settings. Raises `RuntimeError` for failed bounded cutoff searches.

### Parameters

- `lattice`: lattice module with `KIND`, `quantum_numbers`, and construction functions.
- `method`: entropy-method module.
- `N`: finite lattice size. Ignored by `reduced_XP` lattices.
- `n_b`: positive integer region size or a 2D coordinate array for square-lattice regions.
- `qn_max`: integer exclusive upper limit in `range(qn_max)`, or `None` for single-sector lattices.
- `auto_qn`: search for an empirical quantum-number cutoff.
- `check_N`: warn if a supplied `N` is not confirmed converged.
- `auto_N`: search for an empirical lattice-size cutoff.

## `entropy_vs_n_b`

```python
entropy_vs_n_b(
    lattice,
    method,
    N=None,
    n_b_values=None,
    qn_max=None,
    *,
    auto_qn=False,
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
    auto_N=False,
    check_N=False,
    N_tolerance=1e-6,
    max_N=None,
    N_step=10,
    N_consecutive=2,
)
```

Returns `numpy.ndarray` values aligned with `n_b_values`.
