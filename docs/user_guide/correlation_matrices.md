# Correlation and Covariance Matrices

## Position and momentum convention

The covariance-matrix method uses real symmetric matrices `X` and `P`. Its finite-`K` implementation constructs:

```text
X = 1/2 K^-1/2
P = 1/2 K^1/2
```

For a full momentum correlator `P_full`, the continuum helper recovers `X_full = 1/4 P_full^-1`, based on commuting functions of the underlying coupling operator.

For already-reduced covariance lattices, `X_reduced` and `P_reduced` are supplied directly.

## Coupling matrices

The coupling matrix `K` for radial and chain lattices is real and symmetric. `K` is diagonalised with `numpy.linalg.eigh`; matrix square roots are reconstructed in the eigenbasis:

```python
eigval, eigvec = np.linalg.eigh(K)
X = 0.5 * (eigvec * (1.0 / np.sqrt(eigval))) @ eigvec.T
P = 0.5 * (eigvec * np.sqrt(eigval)) @ eigvec.T
```

Eigenvalues should be positive. Negative or zero values indicate an invalid coupling matrix or massless boundary convention and can cause complex or unrepresentable covariance quantities.

## Full matrices

`entropy_from_full_XP(X_full, P_full, n_b, threshold)` and `entropy_from_full_P(P_full, n_b, threshold)` restrict finite full matrices to their leading `n_b x n_b` blocks. The implementation assumes `n_b` is smaller than or equal to the matrix dimension.

## Reduced matrices

The closed-form and square-lattice modules bypass finite complement matrices. They provide the entangling region covariance directly. This is compatible with `entropy_from_reduced_XP` but not with block decomposition.

## Square-lattice correlator tables

`compute_tables(N, n_quad=400, m=0.0)` evaluates translation-invariant tables by Gauss-Legendre integration over the Brillouin zone.

The position and momentum integrands are:

```text
X(dx, dy) proportional to integral cos(dx*x) cos(dy*y) / omega(x,y)
P(dx, dy) proportional to integral cos(dx*x) cos(dy*y) * omega(x,y)
```

`omega(x,y) = sqrt(2(1-cos(x)) + 2(1-cos(y)) + m^2)`.

The module uses one quadrature grid for both tables and combines Fourier factors as `C @ kernel @ C.T`. `_lookup` computes absolute coordinate separations and indexes both tables.
