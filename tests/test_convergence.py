# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Deterministic tests of cutoff rules, including their index conventions."""

from types import SimpleNamespace

import numpy as np
import pytest

from lattices import chain_1d
from methods import cov_matrix_methods
from utils import convergence
from utils.helpers_util import find_cutoff


def test_find_cutoff_diff_mode_requires_consecutive_stable_steps():
    # The changes from N=20->30 and N=30->40 are both below tolerance.
    x_values = [10, 20, 30, 40]
    y_values = [1.0, 0.3, 0.29, 0.289]
    assert (
        find_cutoff(x_values, y_values, epsilon=0.02, mode="diff", consecutive=2) == 30
    )


def test_find_cutoff_abs_mode_returns_first_index_in_stable_tail():
    x_values = list(range(5))
    y_values = [0.2, 0.03, 0.004, 0.001, 0.0005]
    assert find_cutoff(x_values, y_values, epsilon=0.01, mode="abs", consecutive=2) == 2


def test_find_cutoff_returns_none_when_no_window_qualifies():
    assert find_cutoff([0, 1, 2], [1.0, 0.9, 0.8], epsilon=1e-6, mode="diff") is None


def test_find_cutoff_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode must be"):
        find_cutoff([0, 1], [1.0, 0.0], epsilon=0.1, mode="other")


def test_suggest_N_and_qn_cutoffs_return_cutoffs_for_every_region():
    N_values = [10, 20, 30, 40]
    results_N = {
        10: {1: 1.0, 2: 2.0},
        20: {1: 0.5, 2: 1.9},
        30: {1: 0.49, 2: 1.89},
        40: {1: 0.489, 2: 1.889},
    }
    overall_N, per_region_N = convergence.suggest_N_cutoff(
        results_N, N_values, [1, 2], epsilon=0.02, consecutive=2
    )
    assert overall_N == 30
    assert per_region_N == {1: 30, 2: 30}

    qn_values = list(range(5))
    tail = [0.2, 0.03, 0.004, 0.001, 0.0005]
    results_qn = {
        qn: {1: contribution, 2: contribution}
        for qn, contribution in zip(qn_values, tail)
    }
    cutoff_index, per_region_qn = convergence.suggest_qn_cutoff(
        results_qn,
        qn_values,
        [1, 2],
        epsilon=0.01,
        consecutive=2,
    )
    assert cutoff_index == 2
    assert per_region_qn == {1: 2, 2: 2}
    assert cutoff_index + 1 == 3  # qn_max is exclusive.


def test_cutoff_suggestions_return_none_if_any_region_fails():
    results_N = {
        10: {1: 0.0},
        20: {1: 1.0},
        30: {1: 2.0},
    }
    overall, per_region = convergence.suggest_N_cutoff(
        results_N, [10, 20, 30], [1], epsilon=0.01
    )
    assert overall is None
    assert per_region == {1: None}


def test_auto_qn_returns_sum_and_exclusive_cutoff(monkeypatch):
    # A controlled decaying tail makes the selected exclusive cutoff exact.
    contributions = [0.4, 0.1, 0.01, 0.001, 0.00001, 0.000001]
    monkeypatch.setattr(
        convergence,
        "_entropy_for_qn",
        lambda lattice, method, N, n_b, qn: contributions[qn],
    )
    lattice = SimpleNamespace(
        __name__="synthetic_lattice",
        degeneracy=lambda qn: 1.0,
    )

    entropy, qn_max = convergence.compute_entropy_auto_qn(
        lattice,
        object(),
        N=10,
        n_b=2,
        epsilon=2e-5,
        max_qn=len(contributions),
        consecutive=2,
    )
    assert entropy == pytest.approx(sum(contributions), rel=1e-14)
    assert qn_max == 6
    assert (
        convergence.find_qn_cutoff(
            lattice,
            object(),
            N=10,
            n_b=2,
            epsilon=2e-5,
            max_qn=len(contributions),
            consecutive=2,
        )
        == qn_max
    )


def test_auto_qn_raises_if_tail_does_not_converge(monkeypatch):
    monkeypatch.setattr(convergence, "_entropy_for_qn", lambda *args: 1.0)
    lattice = SimpleNamespace(
        __name__="synthetic_lattice",
        degeneracy=lambda qn: 1.0,
    )
    with pytest.raises(RuntimeError, match="No qn cutoff"):
        convergence.compute_entropy_auto_qn(
            lattice, object(), 10, 2, epsilon=1e-6, max_qn=3, consecutive=2
        )


def _synthetic_lattice():
    return SimpleNamespace(__name__="synthetic_lattice", KIND="K")


def test_auto_N_selects_first_stable_sample(monkeypatch):
    # Stable differences begin at the pair N=30->40 and N=40->50.
    entropies = {10: 5.0, 20: 4.0, 30: 3.5, 40: 3.49, 50: 3.489}
    monkeypatch.setattr(
        convergence,
        "compute_entropy",
        lambda lattice, method, N, n_b, *args, **kwargs: entropies[N],
    )

    entropy, selected_N = convergence.compute_entropy_auto_N(
        _synthetic_lattice(),
        object(),
        n_b=2,
        min_N=10,
        max_N=50,
        N_step=10,
        epsilon=0.02,
        consecutive=2,
    )
    assert selected_N == 30
    assert entropy == entropies[selected_N]


def test_auto_N_raises_when_no_sampled_size_converges(monkeypatch):
    monkeypatch.setattr(
        convergence,
        "compute_entropy",
        lambda lattice, method, N, n_b, *args, **kwargs: float(N),
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        convergence.compute_entropy_auto_N(
            _synthetic_lattice(),
            object(),
            n_b=2,
            min_N=10,
            max_N=30,
            N_step=10,
            epsilon=0.01,
            consecutive=2,
        )


def test_check_N_convergence_reports_results_and_selected_size(monkeypatch):
    entropies = {20: 4.0, 30: 3.5, 40: 3.49, 50: 3.489}
    monkeypatch.setattr(
        convergence,
        "compute_entropy",
        lambda lattice, method, N, n_b, *args, **kwargs: entropies[N],
    )
    report = convergence.check_N_convergence(
        _synthetic_lattice(),
        object(),
        N=30,
        n_b=2,
        max_N=50,
        N_step=10,
        epsilon=0.02,
        consecutive=2,
    )
    assert report["converged"] is True
    assert report["suggested_N"] == 30
    assert report["tested_N"] == [30, 40, 50]
    np.testing.assert_allclose(report["differences"], [0.01, 0.001])


def test_convergence_in_N_uses_runner_results(monkeypatch):
    monkeypatch.setattr(
        convergence,
        "compute_entropy",
        lambda lattice, method, N, n_b, qn_max: N + n_b,
    )
    actual = convergence.convergence_in_N(
        chain_1d, cov_matrix_methods, [4, 8], [1, 2], qn_max=None
    )
    assert actual == {4: {1: 5, 2: 6}, 8: {1: 9, 2: 10}}
