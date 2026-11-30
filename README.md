# Entanglement Entropy

Numerical research software for investigating analogue black-hole Hawking radiation and entanglement entropy.

## Motivation and scientific context

<!-- Add the project motivation and links to the papers -->

## What the software provides

- Lattice models in one, two, and three spatial dimensions.
- Three lattice data routes: coupling matrices (`K`), full momentum correlators (`full_P`), and already-reduced position/momentum correlators (`reduced_XP`).
- Covariance-matrix and block-decomposition entropy calculations where supported by the lattice representation.
- Region-size sweeps, lattice-size and quantum-number convergence checks, and bounded automatic cutoff selection.
- Dimension-specific area-law fitting and plotting helpers.

The [tutorial notebook](tutorial/tutorial.ipynb) walks through the package workflows with runnable examples. The [documentation](docs/index.md) describes the architecture, numerical implementation, APIs, and development procedures.

## Installation

The project requires Python and the dependencies declared in `pyproject.toml` (NumPy, SciPy, and Matplotlib). To run the tutorial notebook, install the optional Jupyter dependency as well. From a local clone, create and activate a virtual environment, then install the project in editable mode:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For the notebook environment, install the optional extra with:

```bash
python -m pip install -e ".[notebook]"
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

Editable installation makes the top-level `lattices`, `methods`, and `utils` modules importable while working on the checkout.

## Quick example

Run Python from the repository root (or after installing the project):

```python
from lattices import chain_1d
from methods import cov_matrix_methods
from utils.runner import compute_entropy

entropy = compute_entropy(
    lattice=chain_1d,
    method=cov_matrix_methods,
    N=100,
    n_b=10,
)
print(entropy)
```

See the notebook for quantum-number sectors, alternate lattice kinds, both entropy methods, convergence options, area-law fits, and plotting.

## Repository layout

- `lattices/` — lattice and correlator constructions.
- `methods/` — entropy algorithms.
- `utils/` — runner, convergence, fitting, and plotting.
- `tutorial/` — interactive package walkthrough.
- `docs/` — package and developer documentation.
- `entropy_results.py` — configured script for generating the repository's result figures.

## Validation and examples

Install the test dependency and run the suite from the repository root:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The suite covers lattice construction, both entropy methods, runner dispatch and sector weights, convergence utilities, input validation, and numerical references. The [`tutorial/tutorial.ipynb`](tutorial/tutorial.ipynb) and [`entropy_results.py`](entropy_results.py) also provide executable workflows and examples.

## Continuous integration

GitHub Actions runs three workflows on every push and pull request (and supports manual runs through `workflow_dispatch`):

- **Tests** ([`tests.yml`](.github/workflows/tests.yml)) installs the package with its test extra and runs pytest on Python 3.10–3.13.
- **Code quality** ([`quality.yml`](.github/workflows/quality.yml)) runs Ruff lint checks and verifies test formatting without modifying files.
- **Package build** ([`build.yml`](.github/workflows/build.yml)) builds a wheel and source distribution, then checks them with Twine.

All workflows use read-only repository permissions and do not publish packages.

## Project status

This repository is research software. Numerical cutoff selection is empirical and should be checked for the parameters and accuracy required by a particular study. The scientific motivation and literature references will be added to the section above.