# Utility API

## Area-law fitting

`fit_area_law(n_b_values, entropy_values, lattice, *, frac=None, position="start")`

- returns `(coefficient_dict, fitted_function)`;
- validates equal-length 1D arrays;
- requires finite entropy values;
- requires enough points for the selected dimension;
- rejects an underdetermined rank-deficient fit.
- uses all points by default; when `frac` is given, fits `ceil(frac * n_points)`
  points from `position="start"`, `"middle"`, or `"end"` (`frac` must be in
  `(0, 1]`). Middle selection is centered, with an equal number of omitted
  points on both sides when possible.

`add_area_law_fit(ax, n_b_values, entropy_values, lattice, label=None, *, frac=None, position="start")`

- overlays a smooth fit on a Matplotlib axes;
- accepts the same point-selection options as `fit_area_law`;
- returns `(coefficient_dict, fitted_function)`.

## Plotting

`plot_convergence(...)` returns an axes.

`plot_convergence_pair(...)` returns `(figure, axes)`.

`plot_final_result(...)` returns `(figure, axes, coefficients)`.

`plot_entropy_vs_n_b(...)` expects `series` as a mapping of legend labels to 1D entropy sequences aligned with `n_b_values`.
