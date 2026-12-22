# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""Dimension-specific area-law fits and plotting helpers."""

import numpy as np


_ONE_DIMENSIONAL = {"chain_1d", "closed_form_1d", "continuum_1d"}
_TWO_DIMENSIONAL = {"disk_2d", "square_lattice_2d"}
_THREE_DIMENSIONAL = {"radial_3d"}


def _lattice_model(lattice):
    lattice_name = getattr(lattice, "__name__", "").rsplit(".", 1)[-1]
    if lattice_name in _ONE_DIMENSIONAL:
        return 1
    if lattice_name in _TWO_DIMENSIONAL:
        return 2
    if lattice_name in _THREE_DIMENSIONAL:
        return 3
    raise ValueError(
        f"No area-law fit is defined for lattice {lattice_name!r}"
    )


def _design_matrix(lattice, n_values):
    n = np.asarray(n_values, dtype=float)
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise ValueError("n_b values must be finite and positive")

    dimension = _lattice_model(lattice)
    ones = np.ones_like(n)
    if dimension == 1:
        return np.column_stack((np.log(2 * n) / 6, ones)), ("c", "d")
    if dimension == 2:
        return np.column_stack((n, np.log(n), ones)), ("s", "c", "d")
    return np.column_stack((n ** 2, np.log(n) ** 2, ones)), ("s", "c", "d")


def _select_fit_points(n, entropy, frac, position):
    if position not in ("start", "middle", "end"):
        raise ValueError("position must be 'start', 'middle', or 'end'")

    if frac is None:
        return n, entropy
    if (
        isinstance(frac, (bool, np.bool_))
        or not isinstance(frac, (int, float, np.integer, np.floating))
        or not np.isfinite(frac)
        or frac <= 0
        or frac > 1
    ):
        raise ValueError("frac must be a finite number in the interval (0, 1]")

    count = max(1, int(np.ceil(frac * n.size)))
    if position == "start":
        start = 0
    elif position == "middle":
        start = (n.size - count) // 2
    else:
        start = n.size - count
    stop = start + count
    return n[start:stop], entropy[start:stop]


def fit_area_law(
    n_b_values, entropy_values, lattice, *, frac=None, position="start"
):
    """
    Fits the area law using ordinary least squares (OLS).

    If ``frac`` is None, all predicted points are used for the fit
    (including the offset). If ``frac`` is set, it fits the ceiling of
    ``frac * len(n_b_values)`` points selected from ``position``.

    Returns
    ------- 
    ``(coefficients, fitted_function)``. The coefficient mapping
    uses ``c, d`` in 1D and ``s, c, d`` in 2D and 3D.
    """
    n = np.asarray(n_b_values, dtype=float)
    entropy = np.asarray(entropy_values, dtype=float)
    if n.ndim != 1 or entropy.ndim != 1 or n.shape != entropy.shape:
        raise ValueError("n_b and entropy values must be equal-length 1D sequences")
    if n.size == 0:
        raise ValueError("At least one data point is required")
    if np.any(~np.isfinite(n)) or np.any(n <= 0):
        raise ValueError("n_b values must be finite and positive")
    if np.any(~np.isfinite(entropy)):
        raise ValueError("entropy values must be finite")

    n, entropy = _select_fit_points(n, entropy, frac, position)
    design, names = _design_matrix(lattice, n)
    if len(n) < len(names):
        raise ValueError(
            f"At least {len(names)} data points are required for "
            f"{lattice.__name__}"
        )

    parameters, _, rank, _ = np.linalg.lstsq(design, entropy, rcond=None)
    if rank < len(names):
        raise ValueError("Area-law fit is underdetermined for these n_b values")

    coefficients = dict(zip(names, parameters))

    def fitted_function(n_values):
        fit_design, _ = _design_matrix(lattice, n_values)
        return fit_design @ parameters

    return coefficients, fitted_function


def add_area_law_fit(
    ax,
    n_b_values,
    entropy_values,
    lattice,
    label=None,
    *,
    frac=None,
    position="start",
):
    """Overlay a fitted area-law function, optionally fitting selected points."""
    n = np.asarray(n_b_values, dtype=float)
    coefficients, fitted_function = fit_area_law(
        n, entropy_values, lattice, frac=frac, position=position
    )
    fit_n = np.linspace(np.min(n), np.max(n), 200)
    ax.plot(
        fit_n,
        fitted_function(fit_n),
        linestyle="--",
        label=label or f"{lattice.__name__} area-law fit",
    )
    return coefficients, fitted_function