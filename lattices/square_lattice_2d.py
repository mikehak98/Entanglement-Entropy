"""
Translated from EE_calculation_square_lattice.nb.

This module is self-contained and belongs to a genuinely different family
from lattices/chain_1d.py, continuum_1d.py, and closed_form_1d.py. Those
three all solve the SAME reduced problem -- the 1+1D radial/chain system
left over after the other dimensions have already been integrated out
(that's what makes them three interchangeable "routes" to one answer) --
whereas this module works with the RAW, un-reduced 2D square lattice
directly, site by site, with no dimensional reduction of any kind. The
two are not different routes to the same computation; they are different
computations, for different physical setups. (lattices/disk_2d.py does
reduce a 2D problem, via an angular-momentum decomposition into decoupled
1D radial chains -- this module deliberately does NOT do that.)

Given a precomputed, translation-invariant correlator TABLE (X_table,
P_table) -- where table[dx, dy] is the position/momentum correlator
between two lattice sites separated by (dx, dy) -- this module looks up
the reduced covariance matrix for an ARBITRARY finite region of the 2D
square lattice (any shape, not just square or disk) and applies the
standard Cassini entropy formula directly. There is no angular
decomposition and no quantum-number sum at all here.

Table indexing note: the original notebook indexes its (1-indexed)
Mathematica tables as X[[Abs[dx]+1, Abs[dy]+1]]. Here, with a plain
0-indexed numpy array where row/column 0 already corresponds to
separation 0, the "+1" is dropped -- table[dx, dy] directly.

X_table / P_table can be supplied two ways:
  - externally (e.g. loaded from the same .dat files the original
    notebook imported) via set_tables(X_table, P_table) directly, or
  - computed here via compute_tables(...) / use_computed_tables(...),
    translated directly from your test_X_square.py / test_P_square.py
    -- a standalone 2D dispersion-integral computation specific to this
    direct square-lattice construction (see compute_tables' docstring).

KIND = 'reduced_XP': like closed_form_1d.py, this lattice has no notion
of a finite total system or complement region -- the tables represent an
already-infinite lattice -- so it is only usable with methods.cassini.

Note on build_reduced_XP's signature: to slot into the existing
runner/convergence machinery unchanged, this lattice's "n_b" argument
(as the runner sees it) IS the region itself -- an (n, 2) array of
integer (x, y) coordinates, e.g. from square_region(n) or disk_region(r)
below (or any custom point list) -- rather than a single size number.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

KIND = 'reduced_XP'  # this lattice provides the entangling region's covariance directly

_X_TABLE = None
_P_TABLE = None


def set_tables(X_table, P_table):
    """Register the translation-invariant correlator tables. table[dx, dy]
    (0-indexed) gives the position (X_table) / momentum (P_table)
    correlator between two lattice sites separated by (dx, dy), for
    dx, dy >= 0. Call once before build_reduced_XP."""
    global _X_TABLE, _P_TABLE
    _X_TABLE = np.asarray(X_table, dtype=float)
    _P_TABLE = np.asarray(P_table, dtype=float)


def compute_tables(N, n_quad=400, m=0.0):
    """
    Compute the translation-invariant position/momentum correlator tables
    for an N x N patch of the RAW 2D square lattice (no dimensional
    reduction -- see the module docstring) of a free scalar field of
    mass m, via 2D Gauss-Legendre quadrature of the exact 2D lattice
    dispersion relation

        omega(x, y) = sqrt(2(1 - cos x) + 2(1 - cos y) + m^2)

    over the Brillouin zone x, y in [-pi, pi]. This is a standalone
    computation, specific to this direct square-lattice construction --
    it is not related to, and does not share code or physics with,
    lattices/continuum_1d.py's dispersion integral (see the module
    docstring for why). It is a direct translation of your
    test_X_square.py / test_P_square.py, merged into one function that
    shares the quadrature grid between the two tables:

        P_table[i, j] = <pi_(0,0) pi_(i,j)>
                       = (1/(8 pi^2)) SS cos(i x) cos(j y) * omega(x,y) dx dy
        X_table[i, j] = <phi_(0,0) phi_(i,j)>
                       = (1/(8 pi^2)) SS cos(i x) cos(j y) / omega(x,y) dx dy

    Both tables are evaluated for ALL (i, j) in 0..N-1 at once, via
    C @ K @ C^T (C = the cos(i x) Fourier factors, K = the quadrature
    kernel on the 2D grid) -- one pair of matrix products rather than one
    quadrature call per (i, j) pair, which is what makes a full N x N
    table tractable.

    For m=0, X's integrand has an integrable singularity at (x, y) =
    (0, 0) -- finite in 2D. Gauss-Legendre nodes never land exactly on 0,
    so no special-case regulator is needed.

    Returns (X_table, P_table), each shape (N, N), ready for set_tables().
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
    set_tables(...). Returns (X_table, P_table) too, in case you want to
    inspect or save them."""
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
    """n x n square sublattice: all (x, y) with x, y in 0..n-1.
    Translated from squarelat[n_] (Flatten[Table[{i-1,j-1}, ...]])."""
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
