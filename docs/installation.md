# Installation

## Local installation

The `pyproject.toml` metadata declares NumPy, SciPy, and Matplotlib as runtime dependencies. The optional `notebook` extra installs Jupyter. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

To include Jupyter for the tutorial notebook:

```bash
python -m pip install -e ".[notebook]"
```

The distribution installs the top-level `lattices`, `methods`, and `utils` packages. It does not expose a single `eent` import namespace.
