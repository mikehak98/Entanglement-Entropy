# Entanglement Entropy Package

This repository provides a numerical toolkit for calculating vacuum entanglement entropy in discretised free-scalar-field configurations. It combines lattice geometry, correlation/covariance construction, entropy algorithms, convergence checks, fitting, and plotting.

The package is primarily useful for:

- comparing covariance-matrix and block-decomposition entropy calculations;
- evaluating one-, two-, and three-dimensional lattice geometries;
- sweeping entropy against subsystem size;
- checking lattice-size and angular-quantum-number convergence;
- comparing numerical results with dimension-dependent area-law forms;
- generating publication-style plots.

## Documentation map

- [Installation](installation.md)
- [Quickstart](quickstart.md)
- [Architecture](architecture.md)
- [Lattice geometry](user_guide/lattice_geometry.md)
- [Numerical methods](user_guide/numerical_methods.md)
- [Correlation matrices](user_guide/correlation_matrices.md)
- [Entanglement entropy](user_guide/entanglement_entropy.md)
- [Simulation workflows](user_guide/simulation_workflows.md)
- [Visualisation](user_guide/visualisation.md)
- [API overview](api/overview.md)
- [Examples](examples/basic_simulation.md)
- [Development structure](development/project_structure.md)
- [Testing and validation](development/testing_and_validation.md)
- [Contributing](development/contributing.md)

The [README](../README.md) provides the project overview and local installation steps. The [tutorial notebook](../tutorial/tutorial.ipynb) demonstrates the main workflows. Scientific motivation and literature discussion are intentionally left for the project author to supply.

## Minimal concept map

```mermaid
flowchart LR
    L[Lattice module] --> R[Runner]
    M[Entropy method module] --> R
    R -->|entropy values| C[Convergence and fitting]
    R -->|entropy values| P[Plotting]
```
