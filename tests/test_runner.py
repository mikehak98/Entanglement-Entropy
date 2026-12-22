# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Integration checks for KIND dispatch, sector weights, and runner options."""

import numpy as np
import pytest

from lattices import (
    chain_1d,
    closed_form_1d,
    continuum_1d,
    disk_2d,
    radial_3d,
    square_lattice_2d,
)
from methods import block_decomp_method, cov_matrix_methods
from utils.runner import compute_entropy, entropy_vs_n_b


def test_runner_dispatches_K_full_P_and_reduced_XP_routes():
    # Build independent expected results through each route's direct entrypoint.
    k_expected = cov_matrix_methods.entropy_from_K(chain_1d.build_K(6), n_b=2)
    P_full = continuum_1d.build_full_P(5)
    full_p_expected = cov_matrix_methods.entropy_from_full_P(P_full, n_b=2)
    X_reduced, P_reduced = closed_form_1d.build_reduced_XP(2)
    reduced_expected = cov_matrix_methods.entropy_from_reduced_XP(X_reduced, P_reduced)

    k_result = compute_entropy(chain_1d, cov_matrix_methods, N=6, n_b=2)
    full_p_result = compute_entropy(continuum_1d, cov_matrix_methods, N=5, n_b=2)
    reduced_result = compute_entropy(closed_form_1d, cov_matrix_methods, N=None, n_b=2)

    assert k_result == pytest.approx(k_expected, rel=1e-13, abs=1e-14)
    assert full_p_result == pytest.approx(full_p_expected, rel=1e-13, abs=1e-14)
    assert reduced_result == pytest.approx(reduced_expected, rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("lattice", [closed_form_1d, square_lattice_2d])
def test_runner_rejects_reduced_XP_with_block_method(lattice):
    n_b = 3 if lattice is closed_form_1d else square_lattice_2d.square_region(2)
    if lattice is square_lattice_2d:
        square_lattice_2d.use_computed_tables(N=3, n_quad=24, m=1.0)

    with pytest.raises(NotImplementedError, match="KIND='reduced_XP'"):
        compute_entropy(lattice, block_decomp_method, N=None, n_b=n_b, qn_max=None)


@pytest.mark.parametrize(
    ("lattice", "N", "n_b", "qn_max", "method"),
    [
        (disk_2d, 6, 2, 3, cov_matrix_methods),
        (disk_2d, 6, 2, 3, block_decomp_method),
        (radial_3d, 6, 2, 3, cov_matrix_methods),
        (radial_3d, 6, 2, 3, block_decomp_method),
    ],
)
def test_runner_sector_sum_matches_independent_weighted_sum(
    lattice, N, n_b, qn_max, method
):
    # Calculate sectors explicitly so this checks the runner's weighted sum.
    expected = sum(
        weight * method.entropy_from_K(lattice.build_K(N, qn), n_b)
        for qn, weight in lattice.quantum_numbers(qn_max)
    )
    actual = compute_entropy(lattice, method, N, n_b, qn_max)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-13)


def test_single_sector_runner_accepts_none_and_zero_qn_cutoffs():
    without_cutoff = compute_entropy(
        chain_1d, cov_matrix_methods, N=8, n_b=3, qn_max=None
    )
    zero_cutoff = compute_entropy(chain_1d, cov_matrix_methods, N=8, n_b=3, qn_max=0)
    assert without_cutoff == pytest.approx(zero_cutoff, abs=1e-13)


def test_entropy_vs_n_b_preserves_order_and_matches_single_calculations():
    n_b_values = [1, 3, 5]
    values = entropy_vs_n_b(chain_1d, cov_matrix_methods, N=8, n_b_values=n_b_values)
    expected = [
        compute_entropy(chain_1d, cov_matrix_methods, 8, n_b) for n_b in n_b_values
    ]

    assert values.shape == (len(n_b_values),)
    np.testing.assert_allclose(values, expected, rtol=1e-13, atol=1e-14)
    repeated = entropy_vs_n_b(chain_1d, cov_matrix_methods, N=8, n_b_values=n_b_values)
    np.testing.assert_array_equal(values, repeated)


def test_runner_auto_qn_matches_the_selected_explicit_cutoff():
    from utils.convergence import find_qn_cutoff

    options = dict(
        epsilon=1e-2,
        max_qn=100,
        consecutive=3,
    )
    cutoff = find_qn_cutoff(disk_2d, cov_matrix_methods, N=8, n_b=2, **options)
    automatic = compute_entropy(
        disk_2d,
        cov_matrix_methods,
        N=8,
        n_b=2,
        auto_qn=True,
        qn_tolerance=options["epsilon"],
        max_qn=options["max_qn"],
        qn_consecutive=options["consecutive"],
    )
    explicit = compute_entropy(disk_2d, cov_matrix_methods, N=8, n_b=2, qn_max=cutoff)
    assert automatic == pytest.approx(explicit, rel=1e-13, abs=1e-14)


def test_runner_auto_N_matches_direct_cutoff_search():
    from utils.convergence import compute_entropy_auto_N

    search_options = dict(
        min_N=10,
        max_N=100,
        N_step=10,
        epsilon=1e-3,
        consecutive=2,
    )
    expected, _ = compute_entropy_auto_N(
        chain_1d,
        cov_matrix_methods,
        n_b=2,
        **search_options,
    )
    actual = compute_entropy(
        chain_1d,
        cov_matrix_methods,
        N=search_options["min_N"],
        n_b=2,
        auto_N=True,
        max_N=search_options["max_N"],
        N_step=search_options["N_step"],
        N_tolerance=search_options["epsilon"],
        N_consecutive=search_options["consecutive"],
    )
    assert actual == pytest.approx(expected, rel=1e-13, abs=1e-14)


def test_runner_check_N_warns_when_manual_size_is_not_converged():
    # The check warns but still returns the entropy at the requested N.
    with pytest.warns(RuntimeWarning, match="is not confirmed converged"):
        result = compute_entropy(
            chain_1d,
            cov_matrix_methods,
            N=4,
            n_b=2,
            check_N=True,
            max_N=24,
            N_step=4,
            N_tolerance=1e-10,
            N_consecutive=2,
        )
    assert np.isfinite(result)


def test_runner_rejects_unknown_kind():
    from types import SimpleNamespace

    lattice = SimpleNamespace(
        __name__="unknown_lattice",
        KIND="unknown",
        quantum_numbers=lambda qn_max: iter([(None, 1.0)]),
    )
    with pytest.raises(ValueError, match="Unknown lattice KIND"):
        compute_entropy(lattice, cov_matrix_methods, N=4, n_b=1)
