#!/usr/bin/env python

""" Checks that inverse_cdf returns valid indices when the weights sum to
slightly less than one because of rounding """

import numpy as np
from numpy.testing import assert_array_equal

from particles import resampling as rs


def test_inverse_cdf_almost_one():
    W = np.full(12, 1/12, dtype=np.float32)

    su = np.array([0.9, 0.99, 0.9999, 0.99999999, 0.9999999999999999, 1.0])
    expected = [10, 11, 11, 11, 11, 11]
    assert_array_equal(rs.inverse_cdf(su, W), expected)


if __name__ == "__main__":
    test_inverse_cdf_almost_one()
    print("ok")
