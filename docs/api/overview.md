# API Overview

The package is a collection of modules rather than a package with a declared top-level class hierarchy.

## Import conventions

```python
from lattices import chain_1d, disk_2d, radial_3d
from lattices import closed_form_1d, continuum_1d, square_lattice_2d
from methods import block_decomp_method, cov_matrix_methods
from utils.runner import compute_entropy, entropy_vs_n_b
```

The `lattices` and `methods` package initializers explicitly expose their module collections. `utils` is also an installable package; its submodules are imported directly to avoid introducing import cycles.

## Primary public functions

- [`compute_entropy`](runner_api.md)
- [`entropy_vs_n_b`](runner_api.md)
- [`convergence_in_N` / `convergence_in_qn`](convergence_api.md)
- [`fit_area_law` / `add_area_law_fit`](utilities_api.md)
- [`plot_entropy_vs_n_b` and related helpers](utilities_api.md)

## Public lattice functions

See [Lattice API](lattice_api.md) for the complete lattice-module matrix.

## Public method functions

See [Numerical-method API](methods_api.md).

## Internal helpers

Names beginning with `_` in `methods/helpers.py` and `utils/helpers_util.py` are implementation helpers. They can be useful for debugging but are not guaranteed stable public API.
