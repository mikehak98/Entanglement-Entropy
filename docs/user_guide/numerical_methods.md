# Numerical Methods

## Covariance-matrix method

The covariance method forms `C = X_reduced @ P_reduced`, obtains eigenvalues, and computes:

```text
c_i = sqrt(real eigenvalue of C)
S_i = (c_i + 1/2) log(c_i + 1/2)
      - (c_i - 1/2) log(c_i - 1/2)
```

Terms for which `abs(c_i) - 0.5 < threshold` are set to zero. The default threshold is `1e-10`.

The implementation uses complex square roots and then retains the real part. Finite coupling-matrix calculations use eigenvalues of symmetric matrices, while external covariance matrices are still handled via `numpy.linalg.eigvals`.

## Block-decomposition method

For `Omega = sqrt(K)`, the method splits:

```text
Omega = [A B
         B.T C]
```

where `A` is the subsystem block, `B` its cross block, and `C` the complement block. It reduces the complement using:

```text
Beta = 1/2 B.T A^-1 B
Gamma = C - Beta
BetaPrime = Gamma^-1/2 Beta Gamma^-1/2
```

For eigenvalues `beta_i` of `BetaPrime`, the mode occupations are:

```text
xi_i = beta_i / (1 + sqrt(1 - beta_i^2))
S_i = -log(1 - xi_i) - xi_i log(xi_i)/(1 - xi_i)
```

Terms with `xi_i <= 0` are excluded.

## Quantum-number accumulation

The runner calls the lattice module for each sector and sums:

```text
S_total = sum(weight_i * S_i)
```

The weight is 1 for no-sector 1D lattices, 1/2 for radial 2D degeneracy as implemented, or `2l+1` for radial 3D sectors.

## Full-P shortcut

For `full_P` lattices:

- covariance method: invert `P_full` and scale by `1/4`;
- block method: set `Omega = 2 P_full`.

The continuum 1D lattice therefore avoids explicitly constructing `K`.

## Numerical cutoffs

Quantum-number cutoffs are empirical: weighted contributions are accumulated until the final consecutive contributions are non-increasing and their absolute sum is below a tolerance. This implementation does not prove asymptotic convergence.

Lattice-size cutoffs are empirical adjacent-difference checks: entropy values at consecutive sampled `N` values must differ by less than a tolerance for a required number of steps.
