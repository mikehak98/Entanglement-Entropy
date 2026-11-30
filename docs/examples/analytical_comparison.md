# Analytical-Result Comparison

The repository includes analytical or closed-form 1D and area-law workflows. The closed-form 1D covariance implementation can be compared with the finite continuum calculation.

```python
import numpy as np

from lattices import closed_form_1d, continuum_1d
from methods import cov_matrix_methods
from utils.runner import compute_entropy

n_b = 5
closed_form = compute_entropy(
    closed_form_1d,
    cov_matrix_methods,
    N=None,
    n_b=n_b,
)

for N in (10, 20, 30, 40):
    continuum = compute_entropy(
        continuum_1d,
        cov_matrix_methods,
        N=N,
        n_b=n_b,
    )
    print(N, continuum, abs(continuum - closed_form))
```

The closed-form and continuum results are a numerical comparison, not an automated test. Finite-size errors and quadrature accuracy may remain significant. The tutorial notebook demonstrates additional cross-method and convergence workflows.

For area-law fits, fit known dimension-specific models with `fit_area_law` and inspect coefficients rather than assuming a particular coefficient value:

```python
from lattices import chain_1d
from utils.area_law_fits import fit_area_law
from utils.runner import entropy_vs_n_b
from methods import cov_matrix_methods

n = range(2, 11)
entropy = entropy_vs_n_b(
    chain_1d,
    cov_matrix_methods,
    N=100,
    n_b_values=n,
    qn_max=None,
)
coefficients, fitted = fit_area_law(n, entropy, chain_1d)
```
