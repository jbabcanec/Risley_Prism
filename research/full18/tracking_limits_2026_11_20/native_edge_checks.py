"""Verify optical shape matching, rim acquisition and closed-field motor budgets."""
from fractions import Fraction as Q
import unittest

from extension import bounds
from native_edge import (benchmark, bearing_derivatives, edge_certificate, edge_shape,
                         joining_angles, radius_at)
from radial_optics import full_triple_field, shape


class NativeEdgeTests(unittest.TestCase):
    def overlap(self,a,b):
        self.assertLessEqual(max(a.lower,b.lower),min(a.upper,b.upper))

    def test_annular_join_matches_value_and_tangent(self):
        (x0,y0),_=shape(Q(6,5),0)
        x1,y1,_,_=edge_shape(0,0)
        a,_=joining_angles()
        for old,new in zip((x0,y0),(x1,y1)):
            self.overlap(old.v,new.v)
            self.overlap(a*old.d[0],new.d[0])
        r0,b0,_=bearing_derivatives(x0,y0)
        r1,b1,_=bearing_derivatives(x1,y1)
        self.assertGreater(min(r0.d[0].lower,r1.d[0].lower),0)
        self.overlap(b0/r0.d[0],b1/r1.d[0])

    def test_native_endpoint_is_the_aligned_singular_rim(self):
        radius,gram_partials=full_triple_field()
        x,y,_,_=edge_shape(1,1)
        r,_,_=bearing_derivatives(x,y)
        self.assertLessEqual(max(radius[0],r.v.lower),min(radius[1],r.v.upper))
        self.assertGreater(min(gram_partials),0)
        self.assertLessEqual(r.d[0].lower,0)
        self.assertGreaterEqual(r.d[0].upper,0)
        self.assertLess(r.h[0].upper,0)

    def test_trim_and_rim_acquisition_are_covered(self):
        opt=edge_certificate()
        self.assertGreater(opt['stop_radius_lower'],opt['native_radius_upper']-Q(1,200))
        self.assertLess(radius_at(Q(94,100)).upper,opt['stop_radius_lower']-Q(1,200))
        self.assertLess(opt['first'],Q(3474,1000))
        self.assertLess(opt['second'],Q(365163,1000))
        self.assertLess(opt['face2'],Q(1115,1000))
        with self.assertRaises(ValueError):
            edge_certificate(stop=1)
        with self.assertRaises(ArithmeticError):
            edge_certificate(stop=Q(9,10))

    def test_exact_and_tolerant_initialization_budgets(self):
        report=benchmark()
        v=Q(report['speed_guarantee_mm_s'])
        ve=Q(report['exact_initial_hit_speed_mm_s'])
        delay=Q(report['exact_initial_hit_delay_s'])
        self.assertGreaterEqual(v,Q(3071626,10**8))
        self.assertEqual(ve,Q(7,1000))
        self.assertLess(Q(report['startup_speed_upper_rad_s']),Q(2,5))
        self.assertLess(Q(report['startup_acceleration_upper_rad_s2']),1)
        policy=bounds()
        opt=edge_certificate()
        A=max(policy['acceleration'],opt['first'])
        C=max(policy['curvature'],opt['second'])
        L=max(policy['speed'],opt['first'])
        for speed,error_budget in ((v,Q(1,200)),(ve,Q(1,200)-ve*delay)):
            self.assertGreater(error_budget,0)
            self.assertLessEqual(L*speed,Q(2,5))
            self.assertLessEqual((A/error_budget+C)*speed**2,1)


if __name__=='__main__':
    unittest.main()
