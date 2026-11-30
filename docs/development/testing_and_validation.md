# Testing and Validation

## Running pytest

Install the optional test dependency and run the suite from the repository root:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The suite is divided by concern:

- `test_lattices.py`: matrix construction, sectors, coordinate regions, and square-lattice table lookup.
- `test_covariance_method.py` and `test_block_decomposition.py`: entropy formulae and mathematical helper operations.
- `test_entropy_consistency.py`: independent two-mode reference, cross-method consistency, and subsystem invariants.
- `test_runner.py`: dispatch, sector weighting, sweeps, and automatic/manual convergence routes.
- `test_convergence.py` and `test_input_validation.py`: deterministic cutoff behavior and explicitly implemented validation.
- `test_numerical_validation.py`: independent integral and finite-size convergence checks.

The `numerical` marker identifies numerical-reference and convergence checks. The `slow` marker is reserved for tests that may later be excluded from a fast local run. `tutorial/tutorial.ipynb` demonstrates workflows; `entropy_results.py` is a configured figure-generation script, not a test suite.

## Validation limitations

- Automatic cutoff selection is bounded and empirical.
- Area-law fitting is ordinary least squares, not a model-selection test.
- GitHub Actions runs the test matrix, Ruff checks, and package build validation on pushes and pull requests; the workflows can also be started manually.
- `pyproject.toml` declares Python 3.10 through 3.13 as the supported range, and CI tests each version.
- `LICENSE.txt` remains empty.
- No published analogue-black-hole benchmark dataset is included; the tests therefore validate mathematical references and numerical consistency, not literature-specific physical predictions.
