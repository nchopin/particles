import unittest

import numpy as np
from scipy.stats import multivariate_normal

import particles
from particles import distributions as dists
from particles import state_space_models as ssm


def gaussian_inputs(n, dim):
    rng = np.random.default_rng(732)
    factors = rng.normal(size=(n, dim, dim))
    cov = factors @ factors.transpose(0, 2, 1) + np.eye(dim)
    return rng.normal(size=(n, dim)), rng.normal(size=(n, dim)), cov


class TestVaryingCovNormal(unittest.TestCase):
    def assert_logpdf(self, loc, x, cov):
        n, dim, _ = cov.shape
        means = np.broadcast_to(loc, (n, dim))
        observations = np.broadcast_to(x, (n, dim))
        expected = np.array([
            multivariate_normal.logpdf(observations[k], mean=means[k], cov=cov[k])
            for k in range(n)
        ])
        actual = dists.VaryingCovNormal(loc=loc, cov=cov).logpdf(x)
        self.assertEqual(actual.shape, (n,))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_logpdf_rows(self):
        for n, dim in [(1, 1), (1, 2), (2, 2), (5, 2), (4, 1)]:
            with self.subTest(n=n, dim=dim):
                loc, x, cov = gaussian_inputs(n, dim)
                self.assert_logpdf(loc, x, cov)

    def test_logpdf_shared_inputs(self):
        loc, x, cov = gaussian_inputs(3, 2)
        cases = [
            (0.0, x[0]),
            (loc[0], x[0]),
            (loc[0], x),
            (loc, x[0]),
            (loc[:1], x),
            (loc, x[:1]),
        ]
        for mean, observation in cases:
            with self.subTest(loc_shape=np.shape(mean), x_shape=np.shape(observation)):
                self.assert_logpdf(mean, observation, cov)

    def test_particle_filter_with_varying_observation_covariance(self):
        class Model(ssm.StateSpaceModel):
            def PX0(self):
                return dists.MvNormal(loc=np.zeros(2), cov=np.eye(2))

            def PX(self, t, xp):
                return dists.MvNormal(loc=0.8 * xp, cov=0.1 * np.eye(2))

            def PY(self, t, xp, x):
                cov = (1.0 + 0.1 * x[:, 0] ** 2)[:, None, None] * np.eye(2)
                return dists.VaryingCovNormal(loc=x, cov=cov)

        observations = np.array([[0.3, -0.1], [0.2, 0.4], [-0.1, 0.2]])
        algorithm = particles.SMC(
            fk=ssm.Bootstrap(ssm=Model(), data=observations), N=8, ESSrmin=0.0
        )
        algorithm.run()
        self.assertEqual(algorithm.t, len(observations))
        self.assertEqual(algorithm.wgts.W.shape, (8,))
        self.assertTrue(np.isfinite(algorithm.logLt))
        self.assertTrue(np.isfinite(algorithm.wgts.W).all())
        self.assertAlmostEqual(algorithm.wgts.W.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
