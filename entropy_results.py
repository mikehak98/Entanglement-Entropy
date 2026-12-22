# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

"""
Plot entropy versus region size for each configured lattice/method pair.
Used for the generation of entropy plots in line with [...]; see folder 
``figures`` for the output plots. Note that a complete description of the 
API is given in the README and the tutorial notebook, and the code here is 
not intended to be a general-purpose interface.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lattices import (
    chain_1d,
    closed_form_1d,
    continuum_1d,
    disk_2d,
    radial_3d,
    square_lattice_2d,
)
from methods import block_decomp_method, cov_matrix_methods
from utils.area_law_fits import add_area_law_fit
from utils.presentation import plot_entropy_vs_n_b
from utils.runner import entropy_vs_n_b


DIMENSIONS = {
    chain_1d: "1D",
    closed_form_1d: "1D",
    continuum_1d: "1D",
    disk_2d: "2D",
    square_lattice_2d: "2D",
    radial_3d: "3D",
}
METHOD_LABELS = {
    block_decomp_method: "Block Decomp",
    cov_matrix_methods: "Cov Matrix",
}
LATTICE_TITLE_SUFFIXES = {
    chain_1d: "(chain)",
    closed_form_1d: "(closed form)",
    continuum_1d: "(continuum)",
}

# Each row is (lattice, method, N, max_n_b, qn_max, region_shape).
# N is None for the closed-form lattice, where it is not used.
# For square_lattice_2d, region_shape is "square" or "disk"; N is the
# minimum correlator-table extent and is enlarged if the chosen region needs it.
RUNS = (
    (chain_1d, cov_matrix_methods, 500, 100, None, None),
    (chain_1d, block_decomp_method, 500, 100, None, None),
    (closed_form_1d, cov_matrix_methods, None, 100, None, None),
    (continuum_1d, cov_matrix_methods, 500, 100, None, None),
    (continuum_1d, block_decomp_method, 500, 100, None, None),
    (disk_2d, cov_matrix_methods, 150, 30, 150, None),
    (disk_2d, block_decomp_method, 150, 30, 150, None),
    (radial_3d, cov_matrix_methods, 300, 100, 800, None),
    (radial_3d, block_decomp_method, 300, 100, 800, None),
    (square_lattice_2d, cov_matrix_methods, 30, 30, None, "square"),
    (square_lattice_2d, cov_matrix_methods, 30, 30, None, "disk"),
)


def main():
    figures_dir = Path(__file__).parent / "figures"
    for lattice, method, N, max_n_b, qn_max, region_shape in RUNS:
        n_b_values = list(range(2, max_n_b + 1))
        if lattice is square_lattice_2d:
            region_builders = {
                "square": square_lattice_2d.square_region,
                "disk": square_lattice_2d.disk_region,
            }
            if region_shape not in region_builders:
                raise ValueError(
                    "square_lattice_2d runs require region_shape='square' "
                    "or 'disk'"
                )
            regions = [
                region_builders[region_shape](n) for n in n_b_values
            ]
            needed_extent = (
                max_n_b if region_shape == "square" else 2 * max_n_b + 1
            )
            square_lattice_2d.use_computed_tables(max(N, needed_extent))
        else:
            regions = n_b_values

        entropies = entropy_vs_n_b(
            lattice, method, N, regions, qn_max=qn_max
        )
        label = f"{METHOD_LABELS[method]} {DIMENSIONS[lattice]}"
        title = f"Entropy versus region size: {label}"
        if lattice is square_lattice_2d:
            title = f"{title} ({region_shape})"
        if lattice in LATTICE_TITLE_SUFFIXES:
            title = f"{title} {LATTICE_TITLE_SUFFIXES[lattice]}"
        figure, axes = plot_entropy_vs_n_b(
            n_b_values,
            {label: entropies},
            title=title,
        )
        coefficients, _ = add_area_law_fit(
            axes, n_b_values, entropies, lattice, label="Fit"
        )
        axes.legend()
        lattice_dir = figures_dir / lattice.__name__.rsplit(".", 1)[-1]
        lattice_dir.mkdir(parents=True, exist_ok=True)
        plot_name = label.lower().replace(" ", "_")
        if lattice is square_lattice_2d:
            plot_name = f"{plot_name}_{region_shape}"
        figure.savefig(
            lattice_dir / f"{plot_name}.png",
            dpi=160,
        )
        plt.close(figure)

        print(f"{label}: {coefficients}")

    print(f"Saved plots under {figures_dir}")


if __name__ == "__main__":
    main()