# Project Structure

```text
eent/
├── lattices/          # lattice geometries and correlator constructors
├── methods/           # entropy algorithms
├── utils/             # runner, convergence, fitting, plotting
├── tests/             # pytest unit, integration, and numerical tests
├── figures/           # generated PNG plots
├── tutorial/          # interactive package walkthrough
├── entropy_results.py # batch plot configuration
├── README.md          # overview and installation instructions
└── pyproject.toml     # build metadata and runtime dependencies
```

## Package responsibilities

- `lattices/`: geometry and correlation-matrix construction.
- `methods/`: mathematical entropy extraction.
- `utils/runner.py`: lattice-method dispatch and sector summation.
- `utils/convergence.py`: finite-size and quantum-number cutoffs.
- `utils/area_law_fits.py`: ordinary least-squares area-law fits.
- `utils/presentation.py`: Matplotlib helpers.
- `tests/`: reserved for automated tests; currently contains no Python files.
- `entropy_results.py`: configured batch sweep used to populate `figures/`.

## Development environment

Use a local virtual environment and install the project with `python -m pip install -e .`. The `notebook` extra installs Jupyter for running the tutorial. Run repository scripts with the repository root as the working directory.
