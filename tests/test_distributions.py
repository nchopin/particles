#!/usr/bin/env python

""" Checks that NegativeBinomial.logpdf and ppf match the distribution that
rvs samples from, i.e. scipy.stats.nbinom(n, p) """

import numpy as np
from numpy.testing import assert_allclose
from scipy import stats

from particles import distributions as dists


def test_negative_binomial():
    n, p = 5, 0.3
    d = dists.NegativeBinomial(n=n, p=p)

    x = np.arange(20)
    assert_allclose(d.logpdf(x), stats.nbinom.logpmf(x, n, p))

    u = np.array([0.1, 0.5, 0.9])
    assert_allclose(d.ppf(u), stats.nbinom.ppf(u, n, p))


if __name__ == "__main__":
    test_negative_binomial()
    print("ok")
