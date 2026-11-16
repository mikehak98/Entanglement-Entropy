import unittest

import numpy as np

from lattices import (
    chain_1d,
    closed_form_1d,
    continuum_1d,
    disk_2d,
    radial_3d,
    square_lattice_2d,
)
from utils.area_law_fits import add_area_law_fit, fit_area_law


class AreaLawFitTests(unittest.TestCase):
    def test_dimension_specific_coefficients(self):
        test_cases = (
            (
                chain_1d,
                {"c": 2.5, "d": 0.7},
                lambda n: 2.5 / 6 * np.log(2 * n) + 0.7,
            ),
            (
                closed_form_1d,
                {"c": 2.5, "d": 0.7},
                lambda n: 2.5 / 6 * np.log(2 * n) + 0.7,
            ),
            (
                continuum_1d,
                {"c": 2.5, "d": 0.7},
                lambda n: 2.5 / 6 * np.log(2 * n) + 0.7,
            ),
            (
                disk_2d,
                {"s": 1.2, "c": -0.3, "d": 0.7},
                lambda n: 1.2 * n - 0.3 * np.log(n) + 0.7,
            ),
            (
                square_lattice_2d,
                {"s": 1.2, "c": -0.3, "d": 0.7},
                lambda n: 1.2 * n - 0.3 * np.log(n) + 0.7,
            ),
            (
                radial_3d,
                {"s": 0.4, "c": 0.8, "d": -0.2},
                lambda n: 0.4 * n ** 2 + 0.8 * np.log(n) ** 2 - 0.2,
            ),
        )
        n_values = np.arange(2, 10, dtype=float)

        for lattice, expected, model in test_cases:
            with self.subTest(lattice=lattice.__name__):
                coefficients, fitted = fit_area_law(
                    n_values, model(n_values), lattice
                )
                for name, value in expected.items():
                    self.assertAlmostEqual(coefficients[name], value, places=10)
                np.testing.assert_allclose(fitted(n_values), model(n_values))

    def test_add_area_law_fit_overlays_full_fit_without_table(self):
        from matplotlib.figure import Figure

        n_values = np.arange(2, 8, dtype=float)
        entropy = 0.8 * n_values - 0.2 * np.log(n_values) + 1.0
        axes = Figure().subplots()
        add_area_law_fit(axes, n_values, entropy, disk_2d)
        self.assertEqual(len(axes.lines), 1)
        self.assertEqual(len(axes.tables), 0)
        fitted_n = axes.lines[0].get_xdata()
        expected = 0.8 * fitted_n - 0.2 * np.log(fitted_n) + 1.0
        np.testing.assert_allclose(axes.lines[0].get_ydata(), expected)


if __name__ == "__main__":
    unittest.main()
