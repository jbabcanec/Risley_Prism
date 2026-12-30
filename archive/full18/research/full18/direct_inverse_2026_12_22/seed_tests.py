"""Exact curvature/rank checks and numerical tests of the geometric initializer."""
import unittest

import numpy as np

from research.full18.geometric_inverse_2026_12_22 import jets, jets_rank, shape_multijet
from . import seed


class GeometryTests(unittest.TestCase):
    def test_exact_normal_minors_and_nonflat_anchor(self):
        ranks = {}
        for slots, (p, shared, _, minor) in shape_multijet.report():
            config, _, _ = jets_rank.witness(slots)
            _, horizontal, graph = jets.graph(config, 2)
            self.assertNotEqual(horizontal, 0)
            self.assertNotEqual(graph[1], 0)
            self.assertNotEqual(minor % jets_rank.P, 0)
            ranks[slots] = p + shared
            self.assertEqual(p + shared + 2,
                             3*len(slots) + 11 - (min(slots)-1) - int(len(slots)==1))
        self.assertEqual(ranks, {(1,): 11, (2,): 10, (3,): 9,
                                 (1,2): 15, (1,3): 15, (2,3): 14, (1,2,3): 18})

    def test_similarity_and_tangential_kernel(self):
        t = np.linspace(0., 1., 401)
        z = t + 1j*t*t
        gauge = t*(1-t)*(1+2j*t)
        D = np.column_stack((np.ones_like(z), z, 1j*z, gauge))
        _, J = seed._geometry(z, D, z)
        # Translation returns the quadrature weights in the first column.
        J /= J[:, :1].copy()
        np.testing.assert_allclose(J[:, :3], D[:, :3], atol=1.e-12)
        np.testing.assert_allclose(J[:, 3], 0, atol=4.e-6)

    def test_finite_difference_at_fixed_arclength(self):
        # Solve arclength analytically up to inversion of a monotone scalar.
        # The test includes length drift at the far endpoint.
        t = np.linspace(0., 1., 401)
        z = t + 1j*t*t
        def arc(t, h):
            def primitive(u):
                return (u*np.sqrt(1+u*u) + np.arcsinh(u))/4
            return primitive(2*t+h) - primitive(h)
        q = arc(t, 0)/arc(1., 0)
        def profile(h):
            a = t.copy()
            for _ in range(5):
                a -= (arc(a,h)-q*arc(1.,h))/np.sqrt(1+(2*a+h)**2)
            return a + 1j*a*(a+h)
        h = 1.e-5
        expected = (profile(h) - profile(-h))/(2*h)
        _, J = seed._geometry(z, np.column_stack((np.ones_like(z), 1j*t)), z)
        np.testing.assert_allclose(J[:,1]/J[:,0], expected, atol=4.e-6)

    def test_profile_invariant_to_permutation_and_duplicates(self):
        t = np.linspace(-1., 1., 90)
        cloud = np.column_stack((t + .03*t**2, t**2))
        rng = np.random.default_rng(20261222)
        a = seed.recover(cloud, .1, counts=(1,))
        b = seed.recover(rng.permutation(np.vstack((cloud, cloud[::3]))), .1, counts=(1,))
        self.assertIn(1, a)
        self.assertEqual(a[1]["score"], b[1]["score"])
        np.testing.assert_array_equal(a[1]["x"], b[1]["x"])


if __name__ == "__main__":
    unittest.main()
