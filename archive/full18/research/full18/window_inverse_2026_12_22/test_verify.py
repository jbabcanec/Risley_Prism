"""Analytic open arcs and invariances of the full coupled trajectory proof."""
from fractions import Fraction as Q
import json
import math
import unittest
from unittest.mock import patch

from research.full18.blind_shape_2026_12_22 import verify_curve as closed
from research.full18.window_inverse_2026_12_22 import verify as v


ARC = [0,0,Q(1,8), 0,0,Q(1,20), 0,0,0, 1,1,Q(3,2), 40,3, 0,0,0,0]
K = 1.25/(1.5+math.sqrt(1-1.25/400))
R = 40*K/20/(1.5-K)
COUPLED = list(map(Q,[".125","-.25",".375",".05",".04",".03",
                      ".1",".25",".175","1.5","1.48","1.51","50","3",
                      ".012","-.021","1.2","-1.5"]))


def arc(n):
    return [(R*math.cos(math.pi*i/(2*n)),R*math.sin(math.pi*i/(2*n)))
            for i in range(n+1)]


def sample(x,duration,n):
    ctx = v.arithmetic(106)
    ray = v.Rays([(r,r) for r in map(v.rational,x)],"december",ctx)
    points = []
    for i in range(n+1):
        t = duration*Q(i,n)
        box = ray.trace(ray.orientations(t,t),strict=True)
        points.append(tuple(Q(s.l+s.h,2*ctx.S) for s in box))
    return points


def reverse(x,duration):
    # phi'(t) = phi(duration-t) modulo full turns.
    y = x.copy()
    for i,r in enumerate(x[:3]):
        y[i] = -r
        y[i+6] = (x[i+6]+duration*r+Q(1,2))%1-Q(1,2)
    return y


class WindowTests(unittest.TestCase):
    def test_quarter_circle(self):
        pts = arc(80)
        self.assertIsNone(closed.certify(pts,".02",ARC,2))
        proof = v.certify(pts,".02",ARC,2)
        self.assertTrue(v.verify(pts,".02",ARC,2,proof))
        self.assertEqual(proof["turns"],["0","0","1/4"])
        self.assertEqual(proof["duration_s"],"2")
        self.assertLessEqual(Q(proof["upper_mm"]),Q(".02"))
        # No closing chord is allowed. Neither adding an off-curve point
        # nor ignoring the last tenth of the arc should pass.
        self.assertIsNone(v.certify(pts+[(R/2,R/2)],".02",ARC,2))
        self.assertIsNone(v.certify(pts[:-8],".02",ARC,2))
        self.assertIsNone(v.certify(pts,".02",ARC,"1.8"))

    def test_gap_tangency(self):
        gap = 2*R*math.sin(math.pi/(8*32))
        pts = arc(32)
        self.assertIsNone(v.certify(pts,gap*.999,ARC,2))
        proof = v.certify(pts,gap*1.001,ARC,2)
        self.assertTrue(v.verify(pts,gap*1.001,ARC,2,proof))
        self.assertGreaterEqual(float(Q(proof["curve_to_points_mm"])),gap-1e-12)

    def test_reverse_and_positive_rescaling(self):
        x = COUPLED
        for t in (Q(7,13),Q(11,3),Q(29,3)):
            pts = sample(x,t,1000)
            scaled = [r*Q(3,2) for r in x[:3]]+x[3:]
            for settings,h in ((x,t),(reverse(x,t),t),(scaled,t*Q(2,3))):
                proof = v.certify(pts,".06",settings,h)
                self.assertTrue(v.verify(pts[::-1]+pts[:2],".06",settings,h,proof))
                self.assertEqual(proof["turns"],[str(r*h) for r in settings[:3]])
                self.assertLessEqual(Q(proof["upper_mm"]),Q(".06"))

    def test_guards_inside_open_window(self):
        # At both endpoints the first wedge points inward. In the middle
        # its exit protrudes more than the available half-millimetre gap.
        x = [Q(1,8),0,0, Q(".11"),0,0, Q(1,2),0,0,
             Q("1.5"),1,1, 40,Q(1,2), 0,0,5,0]
        endpoints = sample(x,7,1)
        self.assertIsNone(v.certify(endpoints,100,x,7))
        safe = sample(x,1,96)
        proof = v.certify(safe,".06",x,1)
        self.assertTrue(v.verify(safe,".06",x,1,proof))
        self.assertFalse(proof["global_travel"])

    def test_direct_interval_fallback(self):
        with patch.object(v,"_global",side_effect=v.Wide):
            proof = v.certify(arc(80),".07",ARC,2)
            self.assertTrue(v.verify(arc(80),".07",ARC,2,proof))
            self.assertFalse(proof["global_travel"])

    def test_binding_and_prior(self):
        p = arc(80)
        x = ARC
        proof = json.loads(json.dumps(v.certify(p,".04",x,2)))
        self.assertTrue(v.verify(p,".04",x,2,proof))
        self.assertFalse(v.verify(p,".04",x,2,dict(proof,turns=[0,0,0])))
        self.assertFalse(v.verify(p,".04",x,2,dict(proof,upper_mm="0")))
        self.assertFalse(v.verify(p,".04",x,2,dict(proof,kind="closed_snell_cloud_v1")))
        self.assertFalse(v.verify(p,".04",x,2,dict(proof,global_travel=1)))
        self.assertFalse(v.verify(p,".04",x,"2.00001",proof))
        self.assertFalse(v.verify(p,".05",x,2,proof))
        self.assertFalse(v.verify(p,".04",x,2,None))
        self.assertIsNone(v.certify(p,100,[4]+x[1:],2))
        self.assertIsNone(v.certify(p,100,x[:-1]+[6],2))
        self.assertIsNone(v.certify(p,100,x[:14]+[".04"]+x[15:],2))
        for points,e,chart,h in (([],1,x,2),(p,-1,x,2),(p,1,x[:-1],2),(p,1,x,0)):
            with self.assertRaises(ValueError):
                v.certify(points,e,chart,h)

    def test_stationary_arbitrary_duration(self):
        x = [0]*9+[1]*3+[20,1,0,0,0,0]
        proof = v.certify([(0,0)],0,x,Q(10**50,13))
        self.assertTrue(v.verify([(0,0)],0,x,Q(10**50,13),proof))
        self.assertEqual(proof["upper_mm"],"0")


if __name__=="__main__":
    unittest.main()
