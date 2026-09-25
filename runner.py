"""
Ties a lattice module (defines the geometry/construction route) together
with a method module (defines how entropy is extracted), and provides
the two core entropy computations:

  - compute_entropy:      total S for one (N, n_b), summed over quantum
                           numbers up to qn_max
  - entropy_vs_n_b:       S(n_b) for a range of n_b, at fixed N and qn_max
                           -- this is the "final result" sweep

Convergence sweeps and automatic cutoff selection live in convergence.py,
built on top of _entropy_for_qn / compute_entropy from this module.
Plotting lives in presentation.py.

Lattices can take one of three forms, declared via a module-level KIND
attribute (see lattices/*.py for concrete examples):

  KIND = 'K'          -- build_K(N, qn) returns a coupling matrix. Works
                          with both methods.cassini and methods.srednicki.
  KIND = 'full_P'      -- build_full_P(N, qn) returns the full-lattice
                          momentum correlator directly (no K ever built).
                          Works with both methods, via their
                          entropy_from_full_P (cassini also derives X
                          internally via X = (1/4)P^-1).
  KIND = 'reduced_XP'  -- build_reduced_XP(n_b, qn) returns the entangling
                          region's covariance directly; N is accepted for
                          interface uniformity but ignored (there is no
                          lattice truncation to speak of). Only works with
                          methods.cassini (methods.srednicki needs a
                          complement region to trace out, which this kind
                          of lattice has no notion of, and raises a clear
                          error if asked to run on one).

A lattice with no extra quantum number (e.g. chain_1d, continuum_1d,
closed_form_1d) works transparently: quantum_numbers(qn_max) yields a
single (None, 1.0) term regardless of qn_max.
"""

import numpy as np


def _entropy_for_qn(lattice, method, N, n_b, qn):
    """Dispatches to the right method entry point based on the lattice's
    KIND. Raises a clear, actionable error for incompatible combinations
    rather than an opaque AttributeError."""
    kind = getattr(lattice, 'KIND', 'K')

    if kind == 'K':
        K = lattice.build_K(N, qn)
        return method.entropy_from_K(K, n_b)

    elif kind == 'full_P':
        P_full = lattice.build_full_P(N, qn)
        return method.entropy_from_full_P(P_full, n_b)

    elif kind == 'reduced_XP':
        X_r, P_r = lattice.build_reduced_XP(n_b, qn)  # N ignored -- no truncation here
        if not hasattr(method, 'entropy_from_reduced_XP'):
            raise NotImplementedError(
                f"'{method.__name__}' cannot be used with this lattice: it needs "
                f"access to a finite system's complement region to trace it out, "
                f"but this lattice (KIND='reduced_XP') only provides the entangling "
                f"region's covariance directly, with no complement to speak of "
                f"(it represents an already-taken continuum limit). Use "
                f"methods.cassini instead."
            )
        return method.entropy_from_reduced_XP(X_r, P_r)

    else:
        raise ValueError(f"Unknown lattice KIND: {kind!r}")


def compute_entropy(lattice, method, N, n_b, qn_max):
    """Total entanglement entropy S for region size n_b on a lattice of
    size N (ignored for KIND='reduced_XP' lattices), summing the
    (weighted) contributions of all quantum numbers up to qn_max."""
    total = 0.0
    for qn, weight in lattice.quantum_numbers(qn_max):
        total += weight * _entropy_for_qn(lattice, method, N, n_b, qn)
    return total


def entropy_vs_n_b(lattice, method, N, n_b_values, qn_max):
    """S(n_b) for each n_b in n_b_values, at fixed N and qn_max.
    Returns a numpy array aligned with n_b_values."""
    return np.array([
        compute_entropy(lattice, method, N, n_b, qn_max) for n_b in n_b_values
    ])
