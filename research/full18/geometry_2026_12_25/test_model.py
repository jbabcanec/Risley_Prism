"""Numerical regression and independent vector checks for the timed model.

Run from the repository root with
python -B -m unittest research.full18.geometry_2026_12_25.test_model -v
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose

if __package__:
    from .model import PhysicalError, affine_design, trace
else:
    from model import PhysicalError, affine_design, trace


def _reference(par, t, thicknesses, launch):
    """One laboratory-frame 3-D ray, using unit normals at all six faces."""
    axis = np.array([0., 0., 1.])

    def refract(ray, normal, ratio):
        cosine = ray @ normal
        tangent = ratio * (ray - cosine * normal)
        radicand = 1 - tangent @ tangent
        if cosine <= 0 or radicand <= 0:
            raise ValueError("no transmission")
        return tangent + np.sqrt(radicand) * normal

    def hit(point, direction, normal, z):
        denom = direction @ normal
        distance = (z * axis - point) @ normal / denom
        if denom <= 0 or distance <= 0:
            raise ValueError("nonforward intersection")
        return point + distance * direction

    point = np.r_[par[16:18], -launch]
    ray = np.r_[np.tan(par[14:16]), 1.]
    ray /= np.linalg.norm(ray)
    if launch > 0:
        point = hit(point, ray, axis, 0.)
    z = 0.
    distances = []
    for j, h in enumerate(thicknesses):
        n = par[9 + j]
        ray = refract(ray, axis, 1 / n)
        angle = par[6 + j] + 2 * np.pi * par[j] * t
        normal = np.r_[-np.tan(par[3 + j]) * np.array([np.cos(angle), np.sin(angle)]), 1.]
        normal /= np.linalg.norm(normal)
        exit_point = hit(point, ray, normal, z + h)
        ray = refract(ray, normal, n)
        end = z + h + (par[12] if j == 2 else par[13])
        point = hit(exit_point, ray, axis, end)
        distances.extend([exit_point[2] - z, end - exit_point[2]])
        z = end
    return point[:2], distances


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.par = np.r_[1.3, -1.9, .7, np.deg2rad([12, 9, 10, 10, -13, 6]),
                         1.475, 1.525, 1.500, 125, 8, np.deg2rad([1, -1.5]), 2, -3]
        self.h = np.array([2.3, 4.2, 3.1])
        self.t = np.arange(17) / 20
        self.lengths = np.r_[self.par[16:18], self.par[13], self.par[12], self.h]

    def test_archived_geometry(self):
        # feasibility_2026_11_18/blind_fit.forward_batch, sampled at these ticks
        # with the wedge and launch angles converted to tangent coordinates.
        t = np.array([0, 1, 4, 10, 16, 23, 81, 199]) / 20
        expected = [[43.699524520704614, -5.906980573288019],
                    [36.56505318906038, -3.5625657430166244],
                    [-2.4236919714335574, 11.032346796430065],
                    [2.0496444702969963, -11.19250905879759],
                    [-2.14611139791313, -2.120755409519086],
                    [-3.070664449347816, -30.950947171644682],
                    [5.904016196510737, 9.958189942648668],
                    [42.92108888932363, -7.766115521460298]]
        assert_allclose(trace(self.par, t, [3, 3, 3], 6), expected, atol=2e-12, rtol=0)
        # Scale every length and independently move the reporting plane.
        # The record and all six axial travel distances must scale together.
        ref = np.r_[self.par[16:18], self.par[13], self.par[12], 3, 3, 3]
        distances = affine_design(self.par, t, 6).travel(ref)
        for scale, launch in ((.4, 0.), (1.8, 3.7)):
            par = self.par.copy()
            par[12:14] *= scale
            par[16:18] = scale * ref[:2] + (6 * scale - launch) * np.tan(par[14:16])
            lengths = np.r_[par[16:18], scale * ref[2:]]
            assert_allclose(trace(par, t, lengths[4:], launch), scale * np.array(expected),
                            atol=4e-12, rtol=0)
            assert_allclose(affine_design(par, t, launch).travel(lengths), scale * distances,
                            atol=1e-12, rtol=0)

    def test_unequal_thicknesses_against_independent_rays(self):
        rng = np.random.default_rng(20261225)
        for launch in (0., 1.75, 12.5):
            t = rng.uniform(-.04, .04, size=37)
            par = self.par.copy()
            par[:3] = [-320., 117.3, 266.8]
            par[6:9] = rng.uniform(-np.pi, np.pi, 3)
            positions, distances = zip(*[_reference(par, instant, self.h, launch) for instant in t])
            design = affine_design(par, t, launch)
            self.assertEqual(design.matrix.shape, (len(t), 2, 7))
            self.assertEqual(design.travel_matrix.shape, (len(t), 6, 7))
            design.require_physical(self.lengths)
            assert_allclose(trace(par, t, self.h, launch), positions, atol=2e-12, rtol=0)
            assert_allclose(design.predict(self.lengths), positions, atol=2e-12, rtol=0)
            assert_allclose(design.travel(self.lengths), distances, atol=2e-12, rtol=0)

    def test_affine_coefficients_for_each_length_and_missing_placeholders(self):
        missing = self.par.copy()
        missing[[12, 13, 16, 17]] = np.nan
        design = affine_design(missing, self.t, 7.8)
        for delta in np.eye(7) * .3:
            lengths = self.lengths + delta
            par = self.par.copy()
            par[[16, 17, 13, 12]] = lengths[:4]
            expected = trace(par, self.t, lengths[4:], 7.8)
            assert_allclose(design.predict(lengths), expected, atol=1e-12, rtol=0)
            # Glass plus the following air path always spans h_j + ell_j.
            segments = design.travel(lengths).reshape(-1, 3, 2)
            totals = lengths[4:] + lengths[[2, 2, 3]]
            assert_allclose(segments.sum(axis=2), np.tile(totals, (len(self.t), 1)), atol=1e-12)

    def test_transport_to_a_different_launch_plane(self):
        par = self.par.copy()
        par[16:18] -= 9.7 * np.tan(par[14:16])
        assert_allclose(trace(par, self.t, self.h, 9.7), trace(self.par, self.t, self.h),
                        atol=1e-12, rtol=0)

    def test_first_thickness_confounds_the_entrance_point(self):
        slope = np.tan(self.par[14:16])
        q = slope / np.sqrt(1 + slope @ slope)
        r = q / np.sqrt(self.par[9]**2 - q @ q)
        par = self.par.copy()
        par[16:18] -= .75 * r
        assert_allclose(trace(par, self.t, self.h + [.75, 0, 0]),
                        trace(self.par, self.t, self.h), atol=1e-12, rtol=0)
        design = affine_design(par, self.t)
        null = np.r_[-r, 0, 0, 1, 0, 0]
        assert_allclose(design.matrix @ null, 0, atol=1e-14)
        # The degeneracy preserves the output, not the first glass thickness.
        change = design.travel_matrix @ null
        assert_allclose(change[:, 0], 1, atol=1e-14)
        assert_allclose(change[:, 1:], 0, atol=1e-14)

    def test_identity_index_and_alias(self):
        par = self.par.copy()
        par[9:12] = 1
        total = 2 * par[13] + par[12] + sum(self.h) + 7
        line = par[16:18] + total * np.tan(par[14:16])
        assert_allclose(trace(par, self.t, self.h, 7), np.tile(line, (17, 1)), atol=1e-12)
        aliased = self.par.copy()
        aliased[0] += 100.
        assert_allclose(trace(aliased, self.t, self.h), trace(self.par, self.t, self.h),
                        atol=3e-12, rtol=0)
        self.assertGreater(np.linalg.norm(trace(aliased, [.0525], self.h) -
                                          trace(self.par, [.0525], self.h)), 1.)

    def test_strict_traversal_in_every_slot(self):
        par = self.par.copy()
        par[3:9] = 0
        par[9:12] = 1
        par[12:16] = [1, 1, 0, 0]
        # At t=0 all slopes except the selected one vanish. These choices
        # make one axial glass or air length exactly zero, without refraction.
        for j in range(3):
            par[3:6] = 0
            par[3+j] = .4
            for glass in (True, False):
                with self.subTest(slot=j+1, glass=glass):
                    h = np.ones(3)
                    par[12:14] = 1
                    par[16:18] = [-1 if glass else 1, 0]
                    if glass:
                        h[j] = np.tan(.4)
                    else:
                        par[12 if j == 2 else 13] = np.tan(.4)
                    lengths = np.r_[par[16:18], par[13], par[12], h]
                    design = affine_design(par, [0])
                    k = 2*j + (0 if glass else 1)
                    self.assertEqual(design.travel(lengths)[0, k], 0)
                    with self.assertRaises(PhysicalError):
                        design.require_physical(lengths)
                    with self.assertRaises(PhysicalError):
                        trace(par, [0], h)

    def test_failure_at_one_sample_rejects_record(self):
        par = self.par.copy()
        par[0] = 1
        par[3:9] = [.35, 0, 0, 0, 0, 0]
        par[14:18] = [0, 0, 1, 0]
        h = [.2, 2, 4]
        trace(par, [0], h)
        with self.assertRaisesRegex(PhysicalError, "sample 1.*glass1"):
            trace(par, [0, .5], h)

    def test_direction_failures(self):
        par = self.par.copy()
        par[3:9] = [1, 0, 0, 0, 0, 0]
        par[14:16] = 0
        with self.assertRaisesRegex(PhysicalError, "total internal reflection"):
            trace(par, [0], self.h)
        par[9] = 1
        par[14] = 1
        with self.assertRaisesRegex(PhysicalError, "backward or grazing"):
            affine_design(par, [0])

    def test_invalid_inputs(self):
        for h in ([1, 2], [1, 2, 0], [1, -1, 1], [1, 2, np.nan]):
            with self.assertRaises(ValueError):
                trace(self.par, self.t, h)
        for t in ([], [[0]], [np.inf], [1j]):
            with self.assertRaises(ValueError):
                affine_design(self.par, t)
        for launch in (-1, np.nan, [2]):
            with self.assertRaises(ValueError):
                trace(self.par, self.t, self.h, launch)
        for k, value in ((1, np.nan), (3, -.1), (5, np.pi/2), (9, .9),
                         (12, 0), (13, -1), (15, -np.pi/2), (16, np.inf)):
            bad = self.par.copy()
            bad[k] = value
            with self.assertRaises(ValueError):
                trace(bad, self.t, self.h)
        design = affine_design(self.par, self.t)
        for i in range(2, 7):
            bad = self.lengths.copy()
            bad[i] = 0
            with self.assertRaises(PhysicalError):
                design.require_physical(bad)


if __name__ == "__main__":
    unittest.main()
