# Entanglement Entropy

## Public entry point

Use `utils.runner.compute_entropy` for one entropy value:

```python
compute_entropy(lattice, method, N, n_b, qn_max)
```

The result is a Python `float`. The return type is the sum of per-sector entropies for the specified region.

## Region conventions

- Finite `K` and `full_P` lattices treat `n_b` as a positive integer and use the first `n_b` matrix positions.
- `closed_form_1d` treats `n_b` as the scalar size of the already-reduced matrix.
- `square_lattice_2d` expects `n_b` to be an `(N, 2)` coordinate array.

For a square lattice:

```python
region = square_lattice_2d.square_region(4)
entropy = compute_entropy(
    square_lattice_2d,
    cov_matrix_methods,
    N=None,
    n_b=region,
)
```

The correlator tables must be initialised before this call.

## Result interpretation

The entropy is a scalar sum over quantum-number sectors or over covariance eigenmodes. It is not a discretised entropy density and has no built-in physical units.

For finite methods, subsystem size and lattice truncation both affect the result. `N` must be large enough to contain `n_b` and should be checked with convergence utilities.

## Method compatibility

| Lattice `KIND` | Covariance matrix | Block decomposition |
|---|---|---|
| `K` | Supported | Supported |
| `full_P` | Supported | Supported |
| `reduced_XP` | Supported | Raises `NotImplementedError` |

The block-decomposition method rejects reduced-XP lattices because it cannot trace out a complement that the lattice module did not construct.
