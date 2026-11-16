"""Plot entropy versus region size for each configured lattice/method pair."""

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

# Each row is (lattice, method, N, max_n_b, qn_max).
# N is None for the closed-form lattice, where it is not used.
# For square_lattice_2d, N is the correlator-table extent.
RUNS = (
    (chain_1d, cov_matrix_methods, 500, 100, None),
    (chain_1d, block_decomp_method, 500, 100, None),
    (closed_form_1d, cov_matrix_methods, None, 100, None),
    #(continuum_1d, cov_matrix_methods, 100, 30, None),
    #(continuum_1d, block_decomp_method, 100, 30, None),
    #(disk_2d, cov_matrix_methods, 100, 30, 10),
    #(disk_2d, block_decomp_method, 100, 30, 10),
    #(radial_3d, cov_matrix_methods, 500, 100, 200),
    #(radial_3d, block_decomp_method, 500, 100, 200),
    #(square_lattice_2d, cov_matrix_methods, 10, 10, None),
)


def main():
    figures_dir = Path(__file__).parent / "figures"
    for lattice, method, N, max_n_b, qn_max in RUNS:
        n_b_values = list(range(2, max_n_b + 1))
        if lattice is square_lattice_2d:
            square_lattice_2d.use_computed_tables(N)
            regions = [square_lattice_2d.square_region(n) for n in n_b_values]
        else:
            regions = n_b_values

        entropies = entropy_vs_n_b(
            lattice, method, N, regions, qn_max=qn_max
        )
        label = f"{METHOD_LABELS[method]} {DIMENSIONS[lattice]}"
        title = f"Entropy versus region size: {label}"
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
        figure.savefig(
            lattice_dir / f"{label.lower().replace(' ', '_')}.png",
            dpi=160,
        )
        plt.close(figure)

        print(f"{label}: {coefficients}")

    print(f"Saved plots under {figures_dir}")


if __name__ == "__main__":
    main()