# Lattice API

## Common protocol

```python
KIND
def degeneracy(qn): ...
def quantum_numbers(qn_max): ...
```

The construction name depends on `KIND`:

- `build_K(N, qn)`
- `build_full_P(N, qn)`
- `build_reduced_XP(n_b, qn)`

## `chain_1d`

- `build_K(N, qn=None) -> ndarray`
- `degeneracy(qn=None) -> 1.0`
- `quantum_numbers(qn_max=None)`: yields `(None, 1.0)`.

## `disk_2d`

- `build_K(N, qn) -> ndarray`
- `degeneracy(qn)`: 1 for zero, 2 for positive `qn`.
- `quantum_numbers(qn_max)`: yields `m = 0..qn_max-1`.

## `radial_3d`

- `build_K(N, qn) -> ndarray`
- `degeneracy(qn) -> 2*qn+1`
- `quantum_numbers(qn_max)`: yields `l = 0..qn_max-1`.

## `continuum_1d`

- `build_full_P(N, qn=None) -> ndarray`
- `degeneracy(qn=None) -> 1.0`
- `quantum_numbers(qn_max=None)`: yields `(None, 1.0)`.

## `closed_form_1d`

- `build_reduced_XP(n_b, qn=None) -> (X_reduced, P_reduced)`
- `degeneracy(qn=None) -> 1.0`
- `quantum_numbers(qn_max=None)`: yields `(None, 1.0)`.

`N` is intentionally ignored.

## `square_lattice_2d`

- `set_tables(X_table, P_table)`
- `compute_tables(N, n_quad=400, m=0.0) -> (X_table, P_table)`
- `use_computed_tables(N, n_quad=400, m=0.0) -> (X_table, P_table)`
- `build_reduced_XP(region, qn=None) -> (X_reduced, P_reduced)`
- `square_region(n) -> ndarray` of shape `(n*n, 2)`
- `disk_region(r) -> ndarray` of shape `(number_of_sites, 2)`

`set_tables` stores tables as float arrays. `build_reduced_XP` raises `RuntimeError` if tables have not been registered.
