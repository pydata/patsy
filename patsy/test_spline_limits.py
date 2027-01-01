# This file is part of Patsy
# See file LICENSE.txt for license information.

import numpy as np
from patsy import cc, cr


def test_small_cyclic_splines_reproduce_constants():
    x = np.linspace(0.0, 2.0, 9)
    for df in [1, 2, 3]:
        matrix = cc(x, df=df)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-14)


def test_two_interval_cycle():
    # The interpolant through (0, 0), (1, 1), (2, 0) is symmetric.
    # On [0, 1] it has zero endpoint slopes, hence 3*x**2 - 2*x**3.
    x = np.linspace(0.0, 2.0, 9)
    t = np.minimum(x, 2 - x)
    np.testing.assert_allclose(cc(x, df=2)[:, 1], 3 * t**2 - 2 * t**3, atol=1e-14)


def test_natural_spline_without_interior_knots():
    x = np.linspace(0.0, 1.0, 9)
    np.testing.assert_allclose(cr(x, df=2), np.column_stack((1 - x, x)))
