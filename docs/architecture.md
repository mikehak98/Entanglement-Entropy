# Software Architecture

## Design overview

The repository separates four concerns:

1. **Lattice geometry and correlator construction**: modules in `lattices/` define how physical systems are represented.
2. **Entropy extraction**: modules in `methods/` implement covariance-matrix or block-decomposition algorithms.
3. **Workflow orchestration**: `utils/runner.py` combines a lattice and method, sums quantum-number sectors, and computes sweeps.
4. **Numerical diagnostics and presentation**: `utils/convergence.py`, `utils/area_law_fits.py`, and `utils/presentation.py` validate or display results.

This separation permits the same entropy method to operate on different lattice representations and permits automatic dispatch without changing the lattice modules.

## Component relationships

```mermaid
flowchart TD
    subgraph Lattice["lattice modules"]
        K[K coupling matrices]
        FP[full momentum correlators]
        RX[reduced X/P correlators]
    end

    subgraph Dispatch["dispatch and workflow"]
        H[_entropy_for_qn]
        R[compute_entropy]
        Sweep[entropy_vs_n_b]
    end

    subgraph Methods["entropy methods"]
        CM[covariance matrix]
        BD[block decomposition]
    end

    subgraph Validation["validation and output"]
        Conv[convergence scans]
        Fit[area-law fits]
        Plot[plotting helpers]
    end

    K --> H
    FP --> H
    RX --> H
    R --> H
    H --> CM
    H --> BD
    Sweep --> R
    R --> Conv
    Conv --> R
    R --> Fit
    R --> Plot
```

## Lattice interface

Every lattice module provides:

- `KIND`, one of `K`, `full_P`, or `reduced_XP`;
- `quantum_numbers(qn_max)`, yielding `(quantum_number, degeneracy_weight)` pairs;
- `degeneracy(qn)`;
- one construction function matching `KIND`.

The runner does not enforce a shared class interface. Modules deliberately act as implementations of the same duck-typed protocol.

## Entropy-method interface

The covariance method exposes `entropy_from_K`, `entropy_from_full_P`, `entropy_from_full_XP`, and `entropy_from_reduced_XP`.

The block-decomposition method exposes `entropy_from_K`, `entropy_from_full_P`, and `entropy_from_Omega`. It has no reduced-XP entry point because it requires a finite complement region.

The dispatch helper `_entropy_for_qn` chooses the lattice route and calls the corresponding method entry point.

## Complete data flow

1. The caller selects a lattice module and entropy-method module.
2. `compute_entropy` verifies the region size and quantum-number configuration.
3. For each quantum-number result yielded by the lattice, `_entropy_for_qn` constructs `K`, `P_full`, or `X_reduced/P_reduced`.
4. The method constructs covariance or coupling quantities as required and returns a scalar entropy.
5. The runner multiplies by lattice degeneracy and accumulates a total.
6. Convergence utilities may repeat this workflow for a range of `N` or quantum numbers.
7. Area-law and plotting utilities consume the resulting sequences.

For `K` lattices, region `A` is always represented by the first `n_b` coordinates in the constructed matrix. Two-dimensional square-lattice regions are therefore passed as coordinate lists to `n_b` rather than as a scalar size.
