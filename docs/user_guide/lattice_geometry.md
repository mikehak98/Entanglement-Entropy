# Lattice Geometry

## Geometry representations

Each lattice module declares a `KIND` and supplies the data route required by the entropy methods.

| Module | Dimensions | Representation | `KIND` |
|---|---|---|---|
| `chain_1d` | 1D | Tridiagonal oscillator coupling matrix | `K` |
| `disk_2d` | 2D | Radial coupling matrix with angular quantum number `m` | `K` |
| `radial_3d` | 3D | Radial coupling matrix with angular quantum number `l` | `K` |
| `continuum_1d` | 1D | Full momentum correlator from quadrature | `full_P` |
| `closed_form_1d` | 1D | Reduced position/momentum correlators from analytic forms | `reduced_XP` |
| `square_lattice_2d` | 2D | Translation-invariant correlator lookup on arbitrary coordinate regions | `reduced_XP` |

## 1D chain

`chain_1d.build_K(N, qn)` creates:

```text
K_ii = 2
K_i,i+1 = K_i+1,i = -1
```

It has a single weight-one sector. `qn_max` is ignored.

## Radial 2D disk

`disk_2d.build_K(N, qn)` creates a radial coupling matrix for angular momentum `m`:

- diagonal interior: `2 + m**2 / i**2`;
- inner boundary: `1.5 + m**2`;
- off-diagonal: `-(i + 1.5) / sqrt((i + 1)(i + 2))`.

`degeneracy(m)` is 1 for `m = 0` and 2 for `m > 0`, representing the `+m` and `-m` sectors. `quantum_numbers(qn_max)` yields `0 .. qn_max - 1`.

## Radial 3D lattice

`radial_3d.build_K(N, qn)` uses angular momentum `l`:

- diagonal interior: `2 + (0.5 + l(l+1)) / i**2`;
- inner boundary: `9/4 + l(l+1)`;
- off-diagonal: `-(i + 0.5)**2 / (i(i+1))`.

The degeneracy is `2l + 1`.

## Continuum 1D correlators

`continuum_1d.build_full_P(N, qn)` constructs a size `N` momentum correlator by numerical integration of `omega(k) sin(k*i) sin(k*j)`. The module uses SciPy `integrate.quad` with each matrix element evaluated separately. Region coordinates are the first `n_b` matrix indices.

## Closed-form 1D correlators

`closed_form_1d.build_reduced_XP(n_b, qn)` constructs already-reduced covariance matrices of size `n_b`. The lattice parameter `N` is not used. It supports covariance entropy only.

## 2D square lattice

The square-lattice module does not build a full Hamiltonian. It computes or accepts correlator tables indexed by non-negative separations `(dx, dy)`. Before use, initialise tables with:

```python
from lattices import square_lattice_2d

X_table, P_table = square_lattice_2d.use_computed_tables(
    N=30,
    n_quad=400,
    m=0.0,
)
```

The table extent `N` must cover the maximum coordinate separation in a region. `square_region(n)` creates an `n x n` block. `disk_region(r)` creates integer coordinates satisfying `x**2 + y**2 <= r**2`. Arbitrary coordinate arrays are supported directly through `build_reduced_XP(region)`.
