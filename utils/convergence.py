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
  - find_qn_cutoff:       bounded automatic cutoff search for one (N, n_b)
  - compute_entropy_auto_qn: entropy and selected cutoff in one bounded pass
  - compute_entropy_auto_N: entropy and selected N in one bounded pass
  - check_N_convergence:  check whether a manually selected N is adequate

The cutoff selectors don't replace looking at the plots (presentation.py
can mark the suggested cutoff on them) -- they just turn "does this look
flat yet?" into a reproducible, adjustable numeric criterion, governed by
a tolerance epsilon that you choose. find_qn_cutoff uses an empirical
tail-window criterion and does not provide a rigorous bound on the
infinite remainder.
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


def compute_entropy_auto_qn(
    lattice,
    method,
    N,
    n_b,
    epsilon=1e-8,
    max_qn=1000,
    consecutive=5,
):
    """Return ``(entropy, qn_max)`` using an empirical tail-window test.

    The weighted contributions must be non-increasing across the last
    ``consecutive`` modes, and their absolute sum must be below ``epsilon``.
    This is a practical convergence heuristic, not a rigorous bound on the
    infinite remainder. Raises RuntimeError if no cutoff is found before
    ``max_qn``.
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
    """Find an exclusive qn_max using the bounded empirical tail-window test."""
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
    """Return ``(entropy, N)`` at the first empirically converged lattice size.

    N is sampled from ``min_N`` (or ``max(10, 2*n_b)``) through ``max_N``
    in steps of ``N_step``. Convergence means ``consecutive`` adjacent
    entropy differences are each smaller than ``epsilon``. This is a
    numerical stability check over the sampled sizes, not a rigorous
    error bound.
    """
    from utils.runner import compute_entropy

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
    """Check whether a manually selected N is empirically converged.

    Returns a report containing ``converged``, the first suggested cutoff,
    sampled N values, entropies, and adjacent differences. ``converged`` is
    true only when the first suggested cutoff equals the supplied N.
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
