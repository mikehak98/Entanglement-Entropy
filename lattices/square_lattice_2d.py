# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
2+1D lattice: since the lattice is taken as a square grid, the 2D problem
is not reduced to a 1D chain; there is no dimensional reduction of any
kind.

For this particular lattice, a translation-invariant correlator table is
computed, containing position/momentum correlators between two lattice 
sites separated by (dx, dy). This module looks up the reduced covariance 
matrix for the arbitrary finite region of the 2D square lattice. There
is no angular decomposition and no quantum-number sum required.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

KIND = 'reduced_XP'  # this lattice provides the entangling region's covariance directly

_X_TABLE = None
_P_TABLE = None


def set_tables(X_table, P_table):
    """Register the correlator tables. Table(dx, dy) gives the position
    (X_table) / momentum (P_table) correlator between two lattice sites 
    separated by (dx, dy), for dx, dy >= 0. It should be called before 
    using build_reduced_XP."""
    global _X_TABLE, _P_TABLE
    _X_TABLE = np.asarray(X_table, dtype=float)
    _P_TABLE = np.asarray(P_table, dtype=float)


def compute_tables(N, n_quad=400, m=0.0):
    """
    Compute the translation-invariant position/momentum correlator tables
    for an N x N patch of the 2D square lattice of a free scalar field of
    mass m, via 2D Gauss-Legendre quadrature of the exact dispersion relation

        omega(x, y) = sqrt(2(1 - cos x) + 2(1 - cos y) + m^2)

    over the first Brillouin zone. It can be shown that it shares the quadrature 
    grid between the two tables [1,2]:

        P_table[i, j] = <pi_(0,0) pi_(i,j)>
                       = (1/(8 pi^2)) SS cos(i x) cos(j y) * omega(x,y) dx dy
        X_table[i, j] = <phi_(0,0) phi_(i,j)>
                       = (1/(8 pi^2)) SS cos(i x) cos(j y) / omega(x,y) dx dy

    Both tables are evaluated for all (i, j) in [0,N-1] at once, via
    C @ K @ C^T (C = the cos(i x) Fourier factors, K = the quadrature
    kernel on the 2D grid).

    For the massless case, X's integrand has an integrable singularity at 
    (x, y) = (0, 0). Gauss-Legendre nodes never land exactly on 0, so no 
    special-case regulator is needed.

    Returns: 
        (X_table, P_table) # shape (N, N)
    """
    nodes, weights = leggauss(n_quad)
    x = np.pi * nodes
    w = np.pi * weights

    indices = np.arange(N)
    C = np.cos(np.outer(indices, x))  # (N, n_quad)

    omega = np.sqrt(
        2 * (1 - np.cos(x[:, None]))
        + 2 * (1 - np.cos(x[None, :]))
        + m ** 2
    )
    quad_weights = w[:, None] * w[None, :]

    P_table = (C @ (omega * quad_weights) @ C.T) / (8 * np.pi ** 2)
    X_table = (C @ (quad_weights / omega) @ C.T) / (8 * np.pi ** 2)

    return X_table, P_table


def use_computed_tables(N, n_quad=400, m=0.0):
    """Convenience: compute_tables(...) immediately followed by
    set_tables(...). Returns (X_table, P_table) for saving or 
    inspection."""
    X_table, P_table = compute_tables(N, n_quad=n_quad, m=m)
    set_tables(X_table, P_table)
    return X_table, P_table


def _lookup(table, region):
    region = np.asarray(region)
    dx = np.abs(region[:, 0][:, None] - region[:, 0][None, :])
    dy = np.abs(region[:, 1][:, None] - region[:, 1][None, :])
    max_sep = max(dx.max(initial=0), dy.max(initial=0))
    if max_sep >= table.shape[0] or max_sep >= table.shape[1]:
        raise ValueError(
            f"Region requires separations up to {max_sep}, but the "
            f"correlator table only covers 0..{min(table.shape) - 1}. "
            f"Supply a larger table via set_tables()."
        )
    return table[dx, dy]


def build_reduced_XP(region, qn=None):
    """region: an (n, 2) array/list of integer (x, y) lattice coordinates
    defining the entangling region (any shape). Returns (X_reduced,
    P_reduced), built by looking up each pair's separation in the
    registered correlator tables (see set_tables)."""
    if _X_TABLE is None or _P_TABLE is None:
        raise RuntimeError(
            "No correlator tables registered. Call either "
            "square_lattice_2d.use_computed_tables(N, ...) to build and "
            "register them (see compute_tables' docstring), or "
            "square_lattice_2d.set_tables(X_table, P_table) to register "
            "externally supplied tables, before calling build_reduced_XP."
        )
    X_reduced = _lookup(_X_TABLE, region)
    P_reduced = _lookup(_P_TABLE, region)
    return X_reduced, P_reduced


def degeneracy(qn=None):
    return 1.0


def quantum_numbers(qn_max=None):
    """No angular decomposition, no quantum number: one term, weight 1."""
    yield None, 1.0


def square_region(n):
    """n x n square sublattice: all (x, y) with x, y in 0..n-1."""
    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    return np.column_stack([xs.ravel(), ys.ravel()])


def disk_region(r):
    """Disk-shaped sublattice: all integer (x, y) with x^2 + y^2 <= r^2,
    centered at the origin. Translated from circlelat[r_], but WITHOUT
    the original's hardcoded +/-50 scan range (which silently truncated
    any disk of radius > 50) -- the scan range here is sized to r."""
    lim = int(np.floor(r))
    xs, ys = np.meshgrid(np.arange(-lim, lim + 1), np.arange(-lim, lim + 1), indexing='ij')
    mask = xs ** 2 + ys ** 2 <= r ** 2
    return np.column_stack([xs[mask], ys[mask]])
