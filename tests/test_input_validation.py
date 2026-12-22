# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Checks for error contracts explicitly implemented by the package."""

from types import SimpleNamespace

import pytest

from lattices import chain_1d, closed_form_1d, disk_2d
from methods import cov_matrix_methods
from utils.convergence import (
    check_N_convergence,
    compute_entropy_auto_N,
    compute_entropy_auto_qn,
)
from utils.runner import compute_entropy, entropy_vs_n_b


def test_compute_entropy_requires_region_size():
    with pytest.raises(ValueError, match="n_b must be specified"):
        compute_entropy(chain_1d, cov_matrix_methods, N=8, n_b=None)


def test_quantum_number_lattice_requires_cutoff_or_auto_search():
    with pytest.raises(ValueError, match="requires qn_max"):
        compute_entropy(disk_2d, cov_matrix_methods, N=8, n_b=2)


def test_compute_entropy_rejects_explicit_and_automatic_qn_cutoffs():
    with pytest.raises(ValueError, match="either qn_max or auto_qn"):
        compute_entropy(
            disk_2d,
            cov_matrix_methods,
            N=8,
            n_b=2,
            qn_max=5,
            auto_qn=True,
        )


def test_compute_entropy_rejects_conflicting_N_options():
    with pytest.raises(ValueError, match="either auto_N or check_N"):
        compute_entropy(
            chain_1d,
            cov_matrix_methods,
            N=8,
            n_b=2,
            auto_N=True,
            check_N=True,
        )


def test_entropy_vs_n_b_requires_region_sequence():
    with pytest.raises(ValueError, match="n_b_values must be specified"):
        entropy_vs_n_b(chain_1d, cov_matrix_methods, N=8)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"min_N": 2, "max_N": 10}, "must be larger than region size"),
        ({"min_N": 10, "max_N": 5}, "max_N must be greater"),
        ({"min_N": 4, "max_N": 10, "N_step": 0}, "N_step must be"),
        (
            {"min_N": 4, "max_N": 10, "consecutive": 0},
            "N_consecutive must be",
        ),
    ],
)
def test_auto_N_rejects_invalid_scan_configuration(kwargs, message):
    options = {"min_N": 4, "max_N": 10}
    options.update(kwargs)
    with pytest.raises(ValueError, match=message):
        compute_entropy_auto_N(chain_1d, cov_matrix_methods, n_b=3, **options)


def test_N_convergence_requires_manual_N():
    with pytest.raises(ValueError, match="manually selected N"):
        check_N_convergence(chain_1d, cov_matrix_methods, N=None, n_b=2)


def test_N_convergence_is_not_defined_for_reduced_XP_lattices():
    with pytest.raises(ValueError, match="does not apply"):
        compute_entropy_auto_N(
            closed_form_1d,
            cov_matrix_methods,
            n_b=3,
            min_N=10,
            max_N=20,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"epsilon": 0.0}, "epsilon must be positive"),
        ({"max_qn": 0}, "max_qn must be at least 1"),
        ({"consecutive": 0}, "consecutive must be at least 1"),
    ],
)
def test_auto_qn_rejects_invalid_search_parameters(kwargs, message):
    lattice = SimpleNamespace(
        __name__="synthetic_lattice",
        degeneracy=lambda qn: 1.0,
    )
    options = {"epsilon": 1e-6, "max_qn": 5, "consecutive": 2}
    options.update(kwargs)
    with pytest.raises(ValueError, match=message):
        compute_entropy_auto_qn(lattice, object(), N=10, n_b=2, **options)


def test_auto_N_rejects_nonpositive_tolerance():
    with pytest.raises(ValueError, match="epsilon must be positive"):
        compute_entropy_auto_N(
            chain_1d,
            cov_matrix_methods,
            n_b=2,
            min_N=10,
            max_N=20,
            epsilon=0,
        )


def test_empty_region_sweep_returns_empty_array():
    values = entropy_vs_n_b(chain_1d, cov_matrix_methods, N=8, n_b_values=[])
    assert values.shape == (0,)
