"""
Convergence checking for a chosen lattice/method configuration:

  - convergence_in_N:    S(N, n_b) over a range of N, at fixed qn_max --
                          checks the lattice-size truncation is safe
  - convergence_in_qn:   per-quantum-number contribution to S, over a
                          range of qn, at fixed N -- checks the
                          quantum-number cutoff (qn_max) is safe

  - find_cutoff:          generic epsilon-threshold cutoff selector,
                          operating on any (x, y) sequence
  - suggest_N_cutoff:     applies find_cutoff to a convergence_in_N sweep,
                          across all requested n_b at once
  - suggest_qn_cutoff:    applies find_cutoff to a convergence_in_qn
                          sweep, across all requested n_b at once

The cutoff selectors don't replace looking at the plots (presentation.py
can mark the suggested cutoff on them) -- they just turn "does this look
flat yet?" into a reproducible, adjustable numeric criterion, governed by
a tolerance epsilon that you choose.
"""

import numpy as np

from utils.runner import compute_entropy, _entropy_for_qn


def convergence_in_N(lattice, method, N_range, n_b_values, qn_max):
    """S(N, n_b) for each N in N_range and each n_b in n_b_values, at
    fixed qn_max. Returns {N: {n_b: S}}.

    Use this to check that results have stabilized against the lattice
    truncation N. For a KIND='reduced_XP' lattice, N is ignored by
    construction, so this will (correctly, if unexcitingly) return the
    same S for every N -- a trivial confirmation that the result has no
    lattice-size dependence at all."""
    results = {}
    for N in N_range:
        results[N] = {
            n_b: compute_entropy(lattice, method, N, n_b, qn_max)
            for n_b in n_b_values
        }
    return results


def convergence_in_qn(lattice, method, N, n_b_values, qn_range):
    """The individual (weighted) contribution of each quantum number qn
    in qn_range, for each n_b in n_b_values, at fixed N. Returns
    {qn: {n_b: contribution}} -- NOT a cumulative sum.

    Use this to check that contributions are decaying by the time qn
    reaches the top of qn_range -- i.e. that a qn_max cutoff there is
    safe to use in compute_entropy / convergence_in_N. Not meaningful
    for lattices with no extra quantum number (chain_1d, continuum_1d,
    closed_form_1d) -- there quantum_numbers always yields a single term
    regardless of qn_range."""
    results = {}
    for qn in qn_range:
        weight = lattice.degeneracy(qn)
        results[qn] = {
            n_b: weight * _entropy_for_qn(lattice, method, N, n_b, qn)
            for n_b in n_b_values
        }
    return results


def find_cutoff(x_values, y_values, epsilon, mode='diff', consecutive=1):
    """
    Generic epsilon-threshold cutoff selector.

    mode='diff' (the default -- suited to convergence_in_N, where y is
    the running total S and should stop changing once converged):
        find the smallest x_values[i] such that
            |y[i+1] - y[i]| < epsilon
        holds for `consecutive` consecutive steps onward (so a single
        lucky small step doesn't trigger a premature cutoff).

    mode='abs' (suited to convergence_in_qn, where y is a per-mode
    contribution that should simply become negligible):
        find the smallest x_values[i] such that |y[i]| < epsilon holds
        for `consecutive` consecutive steps onward.

    Returns
    -------
    The x value at which convergence is first achieved, or None if the
    sequence never satisfies the criterion within the given range (in
    which case the range should be extended).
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


def suggest_N_cutoff(results_N, N_range, n_b_values, epsilon, consecutive=1):
    """
    Apply find_cutoff (mode='diff') to a convergence_in_N sweep, for each
    n_b in n_b_values independently, then take the most conservative
    (largest) of those as the overall suggested N cutoff -- since the
    lattice must be large enough to have converged for every n_b you
    care about, not just the smallest one.

    Returns
    -------
    (overall_cutoff, per_n_b_cutoffs) where overall_cutoff is the largest
    of the per-n_b cutoffs (or None if any n_b never converged within
    N_range), and per_n_b_cutoffs is a {n_b: cutoff_or_None} dict so you
    can see which n_b (if any) is the limiting one.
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
    n_b in n_b_values independently, then take the most conservative
    (largest) of those as the overall suggested qn_max cutoff.

    Returns
    -------
    (overall_cutoff, per_n_b_cutoffs) -- same shape as suggest_N_cutoff.
    overall_cutoff + 1 is a natural choice to pass as qn_max downstream
    (since quantum_numbers(qn_max) sweeps qn = 0 .. qn_max-1, you usually
    want to include the qn at which the contribution first became
    negligible, not stop just before it).
    """
    qn_list = list(qn_range)
    per_n_b = {}
    for n_b in n_b_values:
        y = [results_qn[qn][n_b] for qn in qn_list]
        per_n_b[n_b] = find_cutoff(qn_list, y, epsilon, mode='abs', consecutive=consecutive)

    values = list(per_n_b.values())
    overall = max(values) if all(v is not None for v in values) else None
    return overall, per_n_b
