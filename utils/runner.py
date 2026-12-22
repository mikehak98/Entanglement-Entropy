# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
The runner ties a lattice module (defines the geometry, construction route
and therefore Hamiltonian) together with a method module (defines how entropy 
is extracted), and provides the two core entropy computations:

  - compute_entropy:      total S for one (N, n_b), summed over quantum
                          numbers up to qn_max; supports an automated 
                          convergence check/search through auto_qn, auto_N,
                          and manual-N convergence checks

  - entropy_vs_n_b:       S(n_b) for a range of n_b, at fixed N and qn_max; 
                          supports an automated convergence check/search 
                          through auto_qn / auto_N. This is the "final result" 
                          sweep.

Convergence sweeps and automatic cutoff selection are filed in convergence.py,
built on top of _entropy_for_qn / compute_entropy from this module.
Plotting solely lives in presentation.py.

Lattices can take one of three forms, declared via a module-level KIND
attribute (see lattices/*.py for concrete examples):

  KIND = 'K'           -- build_K(N, qn) returns a coupling matrix. Works
                          with both block-decomposition and covariance
                          matrix methods.
  KIND = 'full_P'      -- build_full_P(N, qn) returns the full-lattice
                          momentum correlator directly (no K is constructed).
                          Works with both methods, via the entropy_from_full_P
                          function.
  KIND = 'reduced_XP'  -- build_reduced_XP(n_b, qn) returns the entangling
                          region's covariance directly; N is accepted for
                          interface uniformity but ignored (since N -> infinity,
                          there is no lattice truncation). 

A lattice with no extra quantum number (e.g. chain_1d, continuum_1d,
closed_form_1d) works transparently: quantum_numbers(qn_max) yields a
single (None, 1.0) term regardless of qn_max.
"""

import warnings

import numpy as np
from utils.helpers_util import _entropy_for_qn


def compute_entropy(
    lattice,
    method,
    N=None,
    n_b=None,
    qn_max=None,
    *,
    auto_qn=False, # set to True for automated qn_max selection
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
    auto_N=False, # set to True for automated N_max selection
    check_N=False, # set to True to check a manually supplied N for convergence
    N_tolerance=1e-6,
    max_N=None, # maximum lattice size is also used in automated search
    N_step=10,
    N_consecutive=2,
):
    """Total entanglement entropy S for region size n_b on a lattice of
    size N (ignored for KIND='reduced_XP' lattices, which are N -> infinity
    by default), summing the (weighted) contributions of all quantum numbers 
    up to qn_max.

    Set ``auto_qn=True`` to automatically select a bounded empirical cutoff 
    when qn_max is omitted. ``qn_tolerance``, ``max_qn``, and ``qn_consecutive`` 
    are passed to convergence.find_qn_cutoff. The cutoff search applies only
    to lattices with a non-zero quantum number; single-sector lattices
    continue to work with qn_max=None.

    Set ``auto_N=True`` to automatically choose a lattice size from a bounded 
    numerical convergence scan. N, if provided, is the scan's starting lower 
    bound; otherwise it starts at max(10, 2*n_b). ``check_N=True`` instead checks
    a manually supplied N against larger sizes and warns if it does not
    meet the ``N_tolerance`` convergence criterion. These options require a finite 
    KIND='K' or KIND='full_P' lattice and are mutually exclusive.

    Returns:
    -------
    The total entanglement entropy S(n_b) for the given lattice, method, and
    parameters.
    """
    if n_b is None:
        raise ValueError("n_b must be specified")

    first_qn, _ = next(lattice.quantum_numbers(1))
    has_quantum_number = first_qn is not None

    if qn_max is not None and auto_qn:
        raise ValueError("Specify either qn_max or auto_qn=True, not both")
    if has_quantum_number and qn_max is None and not auto_qn:
        raise ValueError(
            "This lattice requires qn_max; pass an integer or set "
            "auto_qn=True to search for a cutoff."
        )

    if auto_N and check_N:
        raise ValueError("Specify either auto_N or check_N, not both")

    if auto_N:
        from utils.convergence import compute_entropy_auto_N

        if max_N is None:
            max_N = 200
        entropy, _ = compute_entropy_auto_N(
            lattice,
            method,
            n_b,
            min_N=N,
            max_N=max_N,
            N_step=N_step,
            epsilon=N_tolerance,
            consecutive=N_consecutive,
            qn_max=qn_max,
            auto_qn=auto_qn,
            qn_tolerance=qn_tolerance,
            max_qn=max_qn,
            qn_consecutive=qn_consecutive,
        )
        return entropy

    if check_N:
        from utils.convergence import check_N_convergence

        report = check_N_convergence(
            lattice,
            method,
            N,
            n_b,
            max_N=max_N,
            N_step=N_step,
            epsilon=N_tolerance,
            consecutive=N_consecutive,
            qn_max=qn_max,
            auto_qn=auto_qn,
            qn_tolerance=qn_tolerance,
            max_qn=max_qn,
            qn_consecutive=qn_consecutive,
        )
        if not report['converged']:
            warnings.warn(
                f"N={N} is not confirmed converged for {lattice.__name__} "
                f"(epsilon={N_tolerance:g}); suggested_N="
                f"{report['suggested_N']!r}. Increase N or inspect "
                "utils.convergence.check_N_convergence for details.",
                RuntimeWarning,
                stacklevel=2,
            )

    if has_quantum_number and auto_qn:
        from utils.convergence import compute_entropy_auto_qn

        entropy, _ = compute_entropy_auto_qn(
            lattice,
            method,
            N,
            n_b,
            epsilon=qn_tolerance,
            max_qn=max_qn,
            consecutive=qn_consecutive,
        )
        return entropy

    total = 0.0
    for qn, weight in lattice.quantum_numbers(qn_max):
        total += weight * _entropy_for_qn(lattice, method, N, n_b, qn)
    return total


def entropy_vs_n_b(
    lattice,
    method,
    N=None,
    n_b_values=None,
    qn_max=None,
    *,
    auto_qn=False,
    qn_tolerance=1e-8,
    max_qn=1000,
    qn_consecutive=5,
    auto_N=False,
    check_N=False,
    N_tolerance=1e-6,
    max_N=None,
    N_step=10,
    N_consecutive=2,
):
    """
    S(n_b) for each n_b in n_b_values, at fixed N and qn_max.
    Returns a numpy array aligned with n_b_values. With auto_N=True, it
    selects a converged size for each region and evaluates all results at
    the largest selected N so the sweep uses one common lattice size.
    
    Set ``auto_qn=True`` to automatically select a bounded empirical cutoff 
    when qn_max is omitted. ``qn_tolerance``, ``max_qn``, and ``qn_consecutive`` 
    are passed to convergence.find_qn_cutoff. The cutoff search applies only
    to lattices with a non-zero quantum number; single-sector lattices
    continue to work with qn_max=None.
    
    Set ``auto_N=True`` to automatically choose a lattice size from a bounded 
    numerical convergence scan. N, if provided, is the scan's starting lower 
    bound; otherwise it starts at max(10, 2*n_b). ``check_N=True`` instead checks
    a manually supplied N against larger sizes and warns if it does not
    meet the ``N_tolerance`` convergence criterion. These options require a finite 
    KIND='K' or KIND='full_P' lattice and are mutually exclusive.

    Returns:
    -------
    A numpy array of S(n_b) values corresponding to the input n_b_values.
    """
    if n_b_values is None:
        raise ValueError("n_b_values must be specified")
    n_b_values = list(n_b_values)
    if auto_N and check_N:
        raise ValueError("Specify either auto_N or check_N, not both")
    if auto_N:
        if not n_b_values:
            return np.array([])
        from utils.convergence import compute_entropy_auto_N

        scan_max_N = 200 if max_N is None else max_N
        selected_N_values = [
            compute_entropy_auto_N(
                lattice,
                method,
                n_b,
                min_N=N,
                max_N=scan_max_N,
                N_step=N_step,
                epsilon=N_tolerance,
                consecutive=N_consecutive,
                qn_max=qn_max,
                auto_qn=auto_qn,
                qn_tolerance=qn_tolerance,
                max_qn=max_qn,
                qn_consecutive=qn_consecutive,
            )[1]
            for n_b in n_b_values
        ]
        common_N = max(selected_N_values)
        return np.array([
            compute_entropy(
                lattice,
                method,
                common_N,
                n_b,
                qn_max,
                auto_qn=auto_qn,
                qn_tolerance=qn_tolerance,
                max_qn=max_qn,
                qn_consecutive=qn_consecutive,
            )
            for n_b in n_b_values
        ])

    return np.array([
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
            auto_N=auto_N,
            check_N=check_N,
            N_tolerance=N_tolerance,
            max_N=max_N,
            N_step=N_step,
            N_consecutive=N_consecutive,
        )
        for n_b in n_b_values
    ])
