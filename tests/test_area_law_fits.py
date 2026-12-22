# Copyright (C) 2026 Mike Hakvoort
#
# This Source Code Form is subject to the terms of the GNU General Public
# License v3.0 or later. If a copy of the GPL-3.0 was not distributed with 
# this file, you can obtain one at https://www.gnu.org/licenses/gpl-3.0.txt.

import numpy as np
import pytest

from lattices import chain_1d
from utils.area_law_fits import fit_area_law


@pytest.mark.parametrize(
    ("position", "selected"),
    [
        ("start", slice(0, 4)),
        ("middle", slice(2, 6)),
        ("end", slice(4, 8)),
    ],
)
def test_fit_area_law_selects_requested_fraction(position, selected):
    n = np.arange(2, 10)
    entropy = 0.3 * np.log(2 * n) / 6 + 0.7 + np.array(
        [0.2, -0.1, 0.3, -0.4, 0.5, -0.2, 0.1, -0.3]
    )
    x = np.column_stack((np.log(2 * n[selected]) / 6, np.ones(4)))
    expected, _, _, _ = np.linalg.lstsq(x, entropy[selected], rcond=None)

    coefficients, _ = fit_area_law(
        n, entropy, chain_1d, frac=0.5, position=position
    )

    np.testing.assert_allclose(
        [coefficients["c"], coefficients["d"]], expected
    )


def test_fit_area_law_defaults_to_all_points():
    n = np.arange(2, 10)
    entropy = 0.3 * np.log(2 * n) / 6 + 0.7 + np.array(
        [0.2, -0.1, 0.3, -0.4, 0.5, -0.2, 0.1, -0.3]
    )
    x = np.column_stack((np.log(2 * n) / 6, np.ones(n.size)))
    expected, _, _, _ = np.linalg.lstsq(x, entropy, rcond=None)

    coefficients, _ = fit_area_law(n, entropy, chain_1d)

    np.testing.assert_allclose(
        [coefficients["c"], coefficients["d"]], expected
    )


@pytest.mark.parametrize("frac", [0, -0.1, 1.1, np.nan, np.inf])
def test_fit_area_law_rejects_invalid_fraction(frac):
    with pytest.raises(ValueError, match="frac"):
        fit_area_law([2, 3, 4], [1, 2, 3], chain_1d, frac=frac)
