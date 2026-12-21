# Visualisation

## Plotting helpers

`utils.presentation.py` provides:

- `plot_convergence`: entropy against `N` or quantum number;
- `plot_convergence_pair`: two-panel N and quantum-number convergence figure;
- `plot_final_result`: final entropy scatter with optional area-law fit;
- `plot_entropy_vs_n_b`: one or more entropy curves against region size.

Plots use Matplotlib and return figures and/or axes so callers can customise or save them.

## Entropy versus region size

```python
from lattices import chain_1d
from methods import cov_matrix_methods
from utils.presentation import plot_entropy_vs_n_b
from utils.runner import entropy_vs_n_b

n_b = range(2, 51)
values = entropy_vs_n_b(chain_1d, cov_matrix_methods, 500, n_b)
fig, ax = plot_entropy_vs_n_b(
    n_b,
    {"Covariance method": values},
    title="Entanglement entropy of a chain",
)
fig.savefig("chain_entropy.png", dpi=160)
```

## Area-law overlays

`add_area_law_fit(ax, n_b_values, entropy_values, lattice, label=...)` fits and overlays the dimension-specific model. `fit_area_law` returns a coefficient dictionary and a callable fitted function.

Both helpers fit all points by default. To fit a fraction of the supplied points,
pass `frac` and choose `position="start"`, `"middle"`, or `"end"`. For example,
`fit_area_law(n, entropy, chain_1d, frac=0.5, position="middle")` fits the
centered half of the points (rounding the selected point count up).

The 1D model is `c/6 log(2n) + d`. The 2D model is `s n + c log(n) + d`. The 3D model is `s n**2 + c log(n)**2 + d`.

The coefficient dictionaries use names `c/d` in 1D and `s/c/d` in 2D and 3D.

## Repository plot script

`entropy_results.py` contains a batch configuration for the figures under `figures/`. It uses:

- 1D chain and closed-form calculations;
- 2D disk and square-lattice calculations;
- 3D radial calculations;
- both entropy methods where compatible;
- fitted curves and saved PNG output.
