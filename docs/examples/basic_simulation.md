# Basic End-to-End Simulation

This example calculates finite-chain entropy and plots a region-size sweep.

```python
import matplotlib.pyplot as plt

from lattices import chain_1d
from methods import cov_matrix_methods
from utils.presentation import plot_entropy_vs_n_b
from utils.runner import entropy_vs_n_b

n_b_values = range(2, 51)
entropies = entropy_vs_n_b(
    lattice=chain_1d,
    method=cov_matrix_methods,
    N=500,
    n_b_values=n_b_values,
    qn_max=None,
)

fig, ax = plot_entropy_vs_n_b(
    n_b_values,
    {"Chain covariance method": entropies},
    title="Entropy versus region size",
)

ax.axhline(0.0, color="0.8", linewidth=0.8)
fig.tight_layout()
fig.savefig("chain_entropy.png", dpi=160)
plt.close(fig)

print(entropies)
```

The script assumes the repository root is on `sys.path`.
