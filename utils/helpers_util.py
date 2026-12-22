# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Helper functions for the convergence module and runner.
"""

import numpy as np


def _entropy_for_qn(lattice, method, N, n_b, qn):
    """Dispatches to the right method entry point based on the lattice's
    KIND. Raises a clear, actionable error for incompatible combinations."""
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
                f"(it represents an already-taken continuum limit)."
            )
        return method.entropy_from_reduced_XP(X_r, P_r)

    else:
        raise ValueError(f"Unknown lattice KIND: {kind!r}")
    

def find_cutoff(x_values, y_values, epsilon, mode='diff', consecutive=1):
    """
    Generic epsilon-threshold cutoff selector.

    mode='diff':
        find the smallest x_values[i] such that
            |y[i+1] - y[i]| < epsilon
        holds for `consecutive` subsequent steps onward (so a single
        lucky small step doesn't trigger a premature cutoff).
        Mainly suited for convergence_in_N, where y is a sequence of 
        entropies that should converge to a limit.

    mode='abs':
        find the smallest x_values[i] such that |y[i]| < epsilon holds
        for `consecutive` subsequent steps onward. Suited for 
        convergence_in_qn, where y is a per-mode contribution that should
        become negligible.

    Returns
    -------
    The x value at which convergence is first achieved, or None if the
    sequence never satisfies the criterion within the specified range.
    """
    y = np.asarray(y_values, dtype=float)
    x = list(x_values)

    if mode == 'diff':
        metric = np.abs(np.diff(y))
        offset = 1  # metric[i] corresponds to x[i+1]
    elif mode == 'abs':
        metric = np.abs(y)
        offset = 0
    else:
        raise ValueError(f"mode must be 'diff' or 'abs', got {mode!r}")

    below = metric < epsilon
    for i in range(len(below) - consecutive + 1):
        if below[i:i + consecutive].all():
            return x[i + offset]
    return None


def _n_b_size(n_b):
    value = np.asarray(n_b)
    if value.ndim == 0:
        return int(value)
    return len(value)


def _first_stable_N_index(entropies, epsilon, consecutive):
    differences = np.abs(np.diff(entropies))
    for index in range(len(differences) - consecutive + 1):
        if np.all(differences[index:index + consecutive] < epsilon):
            return index
    return None


def _validate_N_scan(lattice, n_b, start_N, max_N, N_step, consecutive):
    if getattr(lattice, 'KIND', 'K') == 'reduced_XP':
        raise ValueError(
            "N convergence does not apply to KIND='reduced_XP' lattices, "
            "which have no finite lattice-size cutoff."
        )
    if not isinstance(N_step, (int, np.integer)) or N_step < 1:
        raise ValueError("N_step must be at least 1")
    if not isinstance(consecutive, (int, np.integer)) or consecutive < 1:
        raise ValueError("N_consecutive must be at least 1")

    region_size = _n_b_size(n_b)
    if start_N is None:
        start_N = max(10, 2 * region_size)
    if not isinstance(start_N, (int, np.integer)):
        raise ValueError("Starting N must be an integer")
    if not isinstance(max_N, (int, np.integer)):
        raise ValueError("max_N must be an integer")
    if start_N <= region_size:
        raise ValueError(
            f"Starting N ({start_N}) must be larger than region size "
            f"n_b ({region_size})."
        )
    if max_N < start_N:
        raise ValueError("max_N must be greater than or equal to starting N")
    return int(start_N)