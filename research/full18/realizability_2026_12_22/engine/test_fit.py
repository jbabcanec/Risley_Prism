"""Structural tests for the floating proposal engine. No measured records."""
from time import perf_counter
import unittest

try:
    import numpy as np
    import scipy
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("floating fit requires NumPy and SciPy") from exc

if __package__:
    from .fit import forward, jacobian, proposals
else:  # unittest discovery from the engine directory
    from fit import forward, jacobian, proposals


def _reference(p, t):
    """Independent scalar construction via the full 3-vector Snell jump."""
    direction = np.array([p[14], p[15], 1.])
    direction /= np.linalg.norm(direction)
    spot = p[16:18] + 6*p[14:16]
    for j in range(3):
        n = p[9+j]
        angle = 2*np.pi*(p[6+j]+t*p[j])
        u = p[3+j]*np.array([np.cos(angle), np.sin(angle)])
        normal = np.r_[-u, 1.]
        normal /= np.linalg.norm(normal)
        inside = np.r_[direction[:2], np.sqrt(n*n - direction[:2]@direction[:2])]
        along = (3 + u@spot)/(inside[2] - u@inside[:2])
        tangent = inside - (inside@normal)*normal
        direction = tangent + np.sqrt(1 - tangent@tangent)*normal
        spot = spot + along*inside[:2]
        gap = p[12] if j == 2 else p[13]
        spot += (gap - u@spot)*direction[:2]/direction[2]
    return spot


class TestFit(unittest.TestCase):
    def setUp(self):
        self.p = np.array([1.12, -.45, 2.09, .125, .098, .061, .02, -.035, .044,
                           1.47, 1.51, 1.40, 117., 7., .014, -.011, 1., -.3])
        self.t = np.array([1., -.21, 1.5, .011, .011, 3.72])

    def test_forward_and_all_native_derivatives(self):
        x, t = self.p, self.t
        x[3] *= -1
        result = forward(x, t)
        np.testing.assert_allclose(result, [_reference(x,u) for u in t], atol=2e-12, rtol=0)
        jac = jacobian(x,t)
        self.assertEqual(jac.shape, (len(t), 2, 18))
        for j in range(18):
            h = 1e-6
            step = np.eye(18)[j]*h
            diff = (forward(x+step,t)-forward(x-step,t))/(2*h)
            np.testing.assert_allclose(jac[:,:,j], diff, atol=1e-7, rtol=1e-7)

    def test_air_and_missed_surface(self):
        x = self.p
        x[9:12] = 1.
        expect = x[16:18] + x[14:16]*(15 + 2*x[13] + x[12])
        np.testing.assert_allclose(forward(x, self.t), np.tile(expect,(len(self.t),1)), atol=1e-12)
        # At t=0 the first exit plane falls past the next entrance.
        x[3], x[6], x[13], x[16] = .3, 0., .5, 5.
        self.assertTrue(np.isnan(forward(x, [0])).all())
        self.assertTrue(np.isnan(jacobian(x, [0])).all())

    def test_irregular_unsorted_repeated_and_different_priors(self):
        t = np.arange(67)*.15
        t += .004*np.cos(t)
        t = np.r_[t[::-1], t[7:10]]
        points = np.array([_reference(self.p, u) for u in t])
        for prior in ("december", "october"):
            candidate = next(proposals(points, .01, t, prior, perf_counter()+5), None)
            self.assertIsNotNone(candidate)
            self.assertLessEqual(np.max(abs(forward(candidate,t)-points)), .01)
            self.assertLessEqual(np.max(abs(candidate[6:9])), .05 if prior=="october" else .5)

    def test_timeout_and_repeated_time_conflict(self):
        points = forward(self.p,self.t)
        self.assertIsNone(next(proposals(points,.01,self.t,"december",perf_counter()-1), None))
        points[3,0] += .03
        self.assertIsNone(next(proposals(points,.01,self.t,"december",perf_counter()+1), None))


if __name__ == "__main__":
    unittest.main()
