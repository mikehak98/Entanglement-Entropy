# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Convergence checking for a chosen lattice/method configuration:

  - convergence_in_N:    S(N, n_b) over a range of N, at fixed qn_max.
                         Checks if the lattice-size truncation is safe
  - convergence_in_qn:   per-quantum-number contribution to S, over a
                          range of qn, at fixed N. Checks if the
                          quantum-number cutoff (qn_max) converges

  - find_cutoff:          generic epsilon-threshold cutoff selector,
                          operating on any (x, y) sequence (in helpers);
                          used in convergence check functions
  - suggest_N_cutoff:     applies find_cutoff to a convergence_in_N sweep,
                          across all requested n_b at once
  - suggest_qn_cutoff:    applies find_cutoff to a convergence_in_qn
                          sweep, across all requested n_b at once
  - find_qn_cutoff:       bounded automatic cutoff search for one (N, n_b)

  - compute_entropy_auto_qn: entropy and selected max qn for convergence
                             in one bounded pass
  - compute_entropy_auto_N: entropy and selected N_max in one bounded pass
  - check_N_convergence:  check whether a manually selected N is adequate
"""

import numpy as np

from utils.runner import compute_entropy, _entropy_for_qn
from utils.helpers_util import (_n_b_size, _first_stable_N_index, 
                                _validate_N_scan, find_cutoff)


def convergence_in_N(lattice, method, N_range, n_b_values, qn_max):
    """
    S(N, n_b) for each N in N_range and each n_b in n_b_values, at
    fixed qn_max.

    This functions checks that results have stabilized against the lattice
    truncation N. For a KIND='reduced_XP' lattice, N is ignored by
    construction, so this will return a constant S for every N.

    Returns
    -------
    {N: {n_b: S}}
    """
    results = {}
    for N in N_range:
        results[N] = {
            n_b: compute_entropy(lattice, method, N, n_b, qn_max)
            for n_b in n_b_values
        }
    return results


def convergence_in_qn(lattice, method, N, n_b_values, qn_range):
    """
    The individual (weighted) contribution of each quantum number qn
    in qn_range, for each n_b in n_b_values, at fixed N.

    This function checks that contributions are decaying by the time qn
    reaches the top of qn_range, i.e. that the selected qn_max cutoff is
    safe to use in compute_entropy / convergence_in_N.
    
    Returns
    -------
    {qn: {n_b: contribution}}
    """
    results = {}
    for qn in qn_range:
        weight = lattice.degeneracy(qn) # computes multiplicity of the quantum number
        results[qn] = {
            n_b: weight * _entropy_for_qn(lattice, method, N, n_b, qn)
            for n_b in n_b_values
        }
    return results


def compute_entropy_auto_qn(
    lattice,
    method,
    N,
    n_b,
    epsilon=1e-8,
    max_qn=1000,
    consecutive=5,
):
    """
    The weighted contributions must be non-increasing across the last
    ``consecutive`` modes, and their absolute sum must be below ``epsilon``.
    Raises RuntimeError if no cutoff is found before ``max_qn``.

    Returns
    -------
    ``(entropy, qn_max)`` using an empirical tail-window test.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if max_qn < 1:
        raise ValueError("max_qn must be at least 1")
    if consecutive < 1:
        raise ValueError("consecutive must be at least 1")

    contributions = []
    total = 0.0
    for qn in range(max_qn):
        contribution = (
            lattice.degeneracy(qn)
            * _entropy_for_qn(lattice, method, N, n_b, qn)
        )
        contributions.append(contribution)
        total += contribution

        if len(contributions) < consecutive:
            continue

        tail_window = contributions[-consecutive:]
        decreasing = all(
            abs(later) <= abs(earlier)
            for earlier, later in zip(tail_window, tail_window[1:])
        )
        if decreasing and sum(abs(value) for value in tail_window) <= epsilon:
            return total, qn + 1

    raise RuntimeError(
        f"No qn cutoff found below max_qn={max_qn} for "
        f"{lattice.__name__} with epsilon={epsilon:g}; increase max_qn "
        "or relax epsilon."
    )


def find_qn_cutoff(
    lattice,
    method,
    N,
    n_b,
    epsilon=1e-8,
    max_qn=1000,
    consecutive=5,
):
    """
    Find an exclusive qn_max using the bounded empirical tail-window test.
    
    Returns
    -------
    The first qn_max such that the last `consecutive` contributions are
    non-increasing and their absolute sum is below `epsilon`. Returns None if
    no such qn_max is found below `max_qn`.
    """
    _, qn_max = compute_entropy_auto_qn(
        lattice,
        method,
        N,
        n_b,
        epsilon=epsilon,
        max_qn=max_qn,
        consecutive=consecutive,
    )
    return qn_max


def compute_entropy_auto_N(
    lattice,
    method,
    n_b,
    *,
    min_N=None,
    max_N=200,
    N_step=10,
    epsilon=1e-6,
    consecutive=2,
    qn_max=None,
    auto_qn=False,
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
):
    """
    N is sampled from ``min_N`` (or ``max(10, 2*n_b)``) through ``max_N``
    in steps of ``N_step``. Convergence means ``consecutive`` adjacent
    entropy differences are each smaller than ``epsilon``. This implements
    a numerical stability check over the sampled sizes.

    Returns
    -------
    ``(entropy, N)`` at the first empirically converged lattice size.
    """

    start_N = _validate_N_scan(
        lattice, n_b, min_N, max_N, N_step, consecutive
    )
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    N_values = list(range(start_N, max_N + 1, N_step))
    entropies = [
        compute_entropy(
            lattice,
            method,
            N,
            n_b,
            qn_max,
            auto_qn=auto_qn,
            qn_tolerance=qn_tolerance,
            max_qn=max_qn,
            qn_consecutive=qn_consecutive,
        )
        for N in N_values
    ]
    stable_index = _first_stable_N_index(entropies, epsilon, consecutive)
    if stable_index is None:
        raise RuntimeError(
            f"Entropy did not converge for {lattice.__name__} by "
            f"max_N={max_N} with epsilon={epsilon:g}; increase max_N, "
            "increase N_step resolution, or relax epsilon."
        )
    return entropies[stable_index], N_values[stable_index]


def check_N_convergence(
    lattice,
    method,
    N,
    n_b,
    *,
    max_N=None,
    N_step=10,
    epsilon=1e-6,
    consecutive=2,
    qn_max=None,
    auto_qn=False,
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
):
    """
    Checks whether a manually selected lattice size N has empirically converged
    based on a pre-selected or computed cutoff value.

    Returns
    -------
    A report containing ``converged`` (True / False) , the first 
    suggested cutoff (if ``converged``= False), sampled N values, entropies, and 
    adjacent differences. ``converged`` is true only when the first suggested cutoff 
    equals the supplied N.
    """

    if N is None:
        raise ValueError("A manually selected N is required for this check")
    if max_N is None:
        max_N = max(200, N + N_step * (consecutive + 1))
    start_N = _validate_N_scan(
        lattice, n_b, N, max_N, N_step, consecutive
    )
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    N_values = list(range(start_N, max_N + 1, N_step))
    entropies = [
        compute_entropy(
            lattice,
            method,
            tested_N,
            n_b,
            qn_max,
            auto_qn=auto_qn,
            qn_tolerance=qn_tolerance,
            max_qn=max_qn,
            qn_consecutive=qn_consecutive,
        )
        for tested_N in N_values
    ]
    differences = list(np.abs(np.diff(entropies)))
    stable_index = _first_stable_N_index(entropies, epsilon, consecutive)
    suggested_N = None if stable_index is None else N_values[stable_index]
    return {
        'converged': suggested_N == start_N,
        'suggested_N': suggested_N,
        'tested_N': N_values,
        'entropies': entropies,
        'differences': differences,
        'epsilon': epsilon,
    }


def suggest_N_cutoff(results_N, N_range, n_b_values, epsilon, consecutive=1):
    """
    Apply find_cutoff (mode='diff') to a convergence_in_N sweep, for each
    n_b in n_b_values independently, then take the largest of the suggested
    N cutoffs, so that the lattice is large enough for each n_b to converge.

    Returns
    -------
    (overall_cutoff, per_n_b_cutoffs) where overall_cutoff is the largest
    of the per-n_b cutoffs (or None if any n_b never converged within
    N_range), and per_n_b_cutoffs is a {n_b: cutoff_or_None} dict so the
    limiting n_b can be identified.
    """
    N_list = list(N_range)
    per_n_b = {}
    for n_b in n_b_values:
        y = [results_N[N][n_b] for N in N_list]
        per_n_b[n_b] = find_cutoff(N_list, y, epsilon, mode='diff', consecutive=consecutive)

    values = list(per_n_b.values())
    overall = max(values) if all(v is not None for v in values) else None
    return overall, per_n_b


def suggest_qn_cutoff(results_qn, qn_range, n_b_values, epsilon, consecutive=1):
    """
    Apply find_cutoff (mode='abs') to a convergence_in_qn sweep, for each
    n_b in n_b_values independently, then take the largest of the suggested
    qn_max cutoffs.

    Returns
    -------
    (overall_cutoff, per_n_b_cutoffs)
    pass overall_cutoff + 1 as a safe qn_max downstream
    """
    qn_list = list(qn_range)
    per_n_b = {}
    for n_b in n_b_values:
        y = [results_qn[qn][n_b] for qn in qn_list]
        per_n_b[n_b] = find_cutoff(qn_list, y, epsilon, mode='abs', consecutive=consecutive)

    values = list(per_n_b.values())
    overall = max(values) if all(v is not None for v in values) else None
    return overall, per_n_b
