# Entropy Method API

## Covariance-matrix method

### `entropy_from_reduced_XP`

```python
entropy_from_reduced_XP(X_reduced, P_reduced, threshold=1e-10)
```

Accepts two square NumPy arrays and returns a float.

### `entropy_from_full_XP`

```python
entropy_from_full_XP(X_full, P_full, n_b, threshold=1e-10)
```

Restricts both matrices to the leading `n_b x n_b` blocks.

### `entropy_from_K`

```python
entropy_from_K(K, n_b, threshold=1e-10)
```

Requires a symmetric coupling matrix. Raises NumPy linear-algebra exceptions for non-diagonalizable or incompatible inputs.

### `entropy_from_full_P`

```python
entropy_from_full_P(P_full, n_b, threshold=1e-10)
```

Recovers `X_full = 0.25 P_full^-1`.

## Block-decomposition method

### `entropy_from_Omega`

```python
entropy_from_Omega(Omega, n_b)
```

Requires a full finite matrix `Omega = sqrt(K)`. The subsystem is the leading `n_b` indices.

### `entropy_from_K`

```python
entropy_from_K(K, n_b)
```

Diagonalises `K` and reconstructs `Omega = sqrt(K)`.

### `entropy_from_full_P`

```python
entropy_from_full_P(P_full, n_b)
```

Sets `Omega = 2 P_full`.
