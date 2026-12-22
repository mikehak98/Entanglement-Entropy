# Contributing

## Scope

Contributions should preserve the modular separation between lattice construction, entropy extraction, workflow orchestration, convergence diagnostics, and plotting.

**Please note**: While this project is currently not my main focus, I am always happy to look at ideas for extensions, remarks and fixes, and other suggestions you may have to extend or improve this package. In case you would like to contribute, please [reach out](mailto:mikehakvoort@gmail.com) and explain your suggested idea before opening a PR.

## Adding a lattice

A lattice module should *always* provide:

1. `KIND = "K"`, `"full_P"`, or `"reduced_XP"`;
2. `build_K`, `build_full_P`, or `build_reduced_XP` matching the declared kind;
3. `degeneracy(qn)`;
4. `quantum_numbers(qn_max)`.

For a single-sector lattice, yield `(None, 1.0)`. For finite lattices, define whether the region is represented by the first `n_b` indices or an explicit coordinate array.

Do not change existing source interfaces merely to introduce an unrelated convenience function.

## Adding an entropy method

A method module should provide the entry points compatible with the lattice kinds it supports:

- finite `K`: `entropy_from_K`;
- full `P`: `entropy_from_full_P`;
- reduced `X/P`: `entropy_from_reduced_XP`.

For unsupported lattice kinds, raise a clear `NotImplementedError` or `ValueError` rather than silently approximating the missing complement.

## Adding validation

Add focused tests for mathematical branches, invalid input, and cross-method consistency. Existing numerical scripts can be adapted, but tests should use small sizes and tight enough tolerances to remain practical.

## Documentation

Source changes should update the relevant [API documentation](../api/overview.md), lattice or method guides, and executable examples.
