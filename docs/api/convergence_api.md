# Convergence API

## Manual sweeps

`convergence_in_N(lattice, method, N_range, n_b_values, qn_max)` returns:

```python
{N: {n_b: entropy}}
```

`convergence_in_qn(lattice, method, N, n_b_values, qn_range)` returns weighted per-quantum-number contributions:

```python
{qn: {n_b: degeneracy(qn) * sector_entropy}}
```

## Cutoff suggestions

- `suggest_N_cutoff(results_N, N_range, n_b_values, epsilon, consecutive=1)`
- `suggest_qn_cutoff(results_qn, qn_range, n_b_values, epsilon, consecutive=1)`

The N function returns `(overall_cutoff, per_n_b_cutoffs)`. The quantum function also returns `(overall_cutoff, per_n_b_cutoffs)` and documentation records that `overall_cutoff + 1` is the exclusive `qn_max`.

## Automatic searches

`find_qn_cutoff(lattice, method, N, n_b, epsilon, max_qn, consecutive)` runs the bounded tail test and returns an exclusive cutoff or raises `RuntimeError`.

`compute_entropy_auto_qn(...)` returns `(entropy, qn_max)`.

`compute_entropy_auto_N(...)` returns `(entropy, N)`.

`check_N_convergence(...)` returns a report dictionary with `converged`, `suggested_N`, `tested_N`, `entropies`, `differences`, and `epsilon`.
