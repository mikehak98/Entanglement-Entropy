# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Small exact checks for lattice matrices, sectors, and coordinate regions."""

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


@pytest.mark.parametrize("N", [1, 2, 5])
def test_chain_build_K_has_expected_tridiagonal_entries(N):
    actual = chain_1d.build_K(N)
    expected = 2 * np.eye(N)
    if N > 1:
        expected += np.diag(-np.ones(N - 1), 1)
        expected += np.diag(-np.ones(N - 1), -1)

    assert actual.shape == (N, N)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, actual.T)


def test_disk_build_K_matches_small_sector_matrices():
    # Entries come directly from disk_2d's diagonal, boundary, and link rules.
    actual_m0 = disk_2d.build_K(3, qn=0)
    expected_m0 = np.array(
        [
            [1.5, -1.5 / np.sqrt(2), 0.0],
            [-1.5 / np.sqrt(2), 2.0, -2.5 / np.sqrt(6)],
            [0.0, -2.5 / np.sqrt(6), 2.0],
        ]
    )
    np.testing.assert_allclose(actual_m0, expected_m0, rtol=0, atol=1e-15)

    actual_m2 = disk_2d.build_K(3, qn=2)
    expected_m2 = np.array(
        [
            [5.5, -1.5 / np.sqrt(2), 0.0],
            [-1.5 / np.sqrt(2), 6.0, -2.5 / np.sqrt(6)],
            [0.0, -2.5 / np.sqrt(6), 3.0],
        ]
    )
    np.testing.assert_allclose(actual_m2, expected_m2, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(actual_m2, actual_m2.T)


def test_radial_3d_build_K_matches_boundary_and_interior_rules():
    # The first radial site has its own diagonal rule and no 0-1 link.
    actual = radial_3d.build_K(4, qn=1)
    expected = np.array(
        [
            [4.25, 0.0, 0.0, 0.0],
            [0.0, 4.5, -1.125, 0.0],
            [0.0, -1.125, 2.625, -25 / 24],
            [0.0, 0.0, -25 / 24, 2 + 2.5 / 9],
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(actual, actual.T)


@pytest.mark.parametrize(
    ("lattice", "qn", "expected_weight"),
    [
        (disk_2d, 0, 1.0),
        (disk_2d, 1, 2.0),
        (disk_2d, 4, 2.0),
        (radial_3d, 0, 1),
        (radial_3d, 1, 3),
        (radial_3d, 4, 9),
    ],
)
def test_radial_sector_degeneracy(lattice, qn, expected_weight):
    assert lattice.degeneracy(qn) == expected_weight


@pytest.mark.parametrize(
    "lattice",
    [chain_1d, continuum_1d, closed_form_1d, square_lattice_2d],
)
def test_single_sector_lattices_yield_one_unit_weight_term(lattice):
    assert list(lattice.quantum_numbers(qn_max=None)) == [(None, 1.0)]
    assert list(lattice.quantum_numbers(qn_max=0)) == [(None, 1.0)]


@pytest.mark.parametrize(
    ("lattice", "maximum"),
    [(disk_2d, 4), (radial_3d, 4)],
)
def test_radial_quantum_number_cutoff_is_exclusive(lattice, maximum):
    sectors = list(lattice.quantum_numbers(qn_max=maximum))
    assert [qn for qn, _ in sectors] == list(range(maximum))
    assert len(sectors) == maximum
    assert list(lattice.quantum_numbers(qn_max=0)) == []


@pytest.mark.parametrize(
    ("lattice", "qn"),
    [
        (chain_1d, None),
        (disk_2d, 0),
        (disk_2d, 2),
        (radial_3d, 0),
        (radial_3d, 2),
    ],
)
def test_coupling_matrices_are_positive_definite(lattice, qn):
    # Positive eigenvalues are needed by the methods' real matrix square roots.
    matrix = lattice.build_K(6, qn)
    assert np.all(np.linalg.eigvalsh(matrix) > 0)


def test_square_region_returns_exact_coordinate_set():
    actual = {tuple(point) for point in square_lattice_2d.square_region(2)}
    expected = {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert actual == expected


@pytest.mark.parametrize(
    ("radius", "expected"),
    [
        (0, {(0, 0)}),
        (1, {(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)}),
    ],
)
def test_disk_region_returns_exact_integer_sites(radius, expected):
    actual = {tuple(point) for point in square_lattice_2d.disk_region(radius)}
    assert actual == expected


def test_square_lattice_lookup_uses_absolute_separations_and_preserves_order():
    # Encoded table values make each (dx, dy) lookup independently visible.
    x_table = np.fromfunction(lambda dx, dy: 10 * dx + dy, (4, 4))
    p_table = np.fromfunction(lambda dx, dy: 100 + 10 * dx + dy, (4, 4))
    square_lattice_2d.set_tables(x_table, p_table)
    region = np.array([[0, 0], [1, 2], [-2, 1]])

    X, P = square_lattice_2d.build_reduced_XP(region)
    expected_X = np.array([[0, 12, 21], [12, 0, 31], [21, 31, 0]])
    np.testing.assert_array_equal(X, expected_X)
    np.testing.assert_array_equal(P, expected_X + 100)


def test_square_lattice_lookup_requires_registered_and_sufficient_tables():
    with pytest.raises(RuntimeError, match="No correlator tables registered"):
        square_lattice_2d.build_reduced_XP([[0, 0]])

    square_lattice_2d.set_tables(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="requires separations"):
        square_lattice_2d.build_reduced_XP([[0, 0], [2, 0]])


@pytest.mark.numerical
def test_square_lattice_quadrature_converges_towards_high_order_reference():
    # The 96-node result is a numerical quadrature reference, not a physical datum.
    coarse_X, coarse_P = square_lattice_2d.compute_tables(N=3, n_quad=12, m=1.0)
    fine_X, fine_P = square_lattice_2d.compute_tables(N=3, n_quad=32, m=1.0)
    reference_X, reference_P = square_lattice_2d.compute_tables(N=3, n_quad=96, m=1.0)

    coarse_error = np.linalg.norm(coarse_X - reference_X) + np.linalg.norm(
        coarse_P - reference_P
    )
    fine_error = np.linalg.norm(fine_X - reference_X) + np.linalg.norm(
        fine_P - reference_P
    )
    assert fine_error < coarse_error
    np.testing.assert_allclose(fine_X, fine_X.T, atol=1e-14)
    np.testing.assert_allclose(fine_P, fine_P.T, atol=1e-14)
