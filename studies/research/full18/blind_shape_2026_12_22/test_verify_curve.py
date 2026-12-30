"""Independent checks for the unordered continuous Hausdorff proof."""
from fractions import Fraction as Q
import json
import math
import random
import unittest

from research.full18.blind_shape_2026_12_22 import verify_curve as vc


CIRCLE = [0,0,.125, 0,0,.05, 0,0,0, 1,1,1.5, 40,3, 0,0,0,0]
K = 1.25/(1.5+math.sqrt(1-.05**2*1.25))
R = 40*K*.05/(1.5-K)


def circle(n):
    return [(R*math.cos(math.tau*i/n),R*math.sin(math.tau*i/n)) for i in range(n)]


def samples(x,n):
    ctx = vc.arithmetic(100)
    ray = vc.Rays([(vc.rational(z),vc.rational(z)) for z in x],"december",ctx)
    pts = []
    for i in range(n):
        t = Q(8*i,n)
        p = ray.trace(ray.orientations(t,t),strict=True)
        pts.append(tuple(Q(u.l+u.h,2*ctx.S) for u in p))
    return pts


class CurveTests(unittest.TestCase):
    def test_chord_envelope_exact(self):
        # Independent brute force over every pairwise intersection.
        rng = random.Random(399)
        for case in range(140):
            u,v = [rng.randrange(-4,5) for _ in range(2)]
            a = u*u+v*v
            points = [(rng.randrange(-6,7),rng.randrange(-6,7))
                      for i in range(1+case%9)]
            lines = [(x*u+y*v,x*x+y*y) for x,y in points]
            knots = [Q(0),Q(1)]
            for b,c in lines:
                for d,e in lines:
                    if b!=d:
                        t = Q(c-e,2*(b-d))
                        if 0<t<1:
                            knots.append(t)
            sq = max(min((x-u*t)**2+(y-v*t)**2 for x,y in points) for t in knots)
            m = vc._envelope(a,lines)
            self.assertLessEqual(sq,m*m)
            if m:
                self.assertGreater(sq,(m-1)**2)

    def test_hidden_gap(self):
        # Each sample lies on the circle to floating precision. The center
        # of an unsampled angular gap realizes the opposite directed error.
        points = circle(64)
        gap = 2*R*math.sin(math.pi/128)
        self.assertIsNone(vc.certify(points,gap*.999,CIRCLE,8))
        proof = vc.certify(points,gap*1.001,CIRCLE,8)
        self.assertTrue(vc.verify(points,gap*1.001,CIRCLE,8,proof))
        self.assertGreater(proof["depth"],0)
        self.assertGreaterEqual(float(Q(proof["curve_to_points_mm"])),gap-1e-12)
        self.assertLess(float(Q(proof["points_to_curve_mm"])),gap/10)

    def test_outlier_and_reverse_refinement(self):
        points = circle(320)
        inside = points+[(R+.029995,0)]
        proof = vc.certify(inside,".03",CIRCLE,8)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["leaves"],proof["initial"])
        self.assertGreater(proof["nodes"],proof["leaves"])
        self.assertGreaterEqual(Q(proof["points_to_curve_mm"]),Q(".029994"))
        self.assertLessEqual(Q(proof["upper_mm"]),Q(".03"))
        self.assertIsNone(vc.certify(points+[(R+.03001,0)],".03",CIRCLE,8))

    def test_order_duplicate_and_binding(self):
        p = circle(120)
        proof = vc.certify(p,".05",CIRCLE,8)
        proof = json.loads(json.dumps(proof))
        self.assertTrue(vc.verify(p[::2]+p[1::2]+p[:10],".05",CIRCLE,8,proof))
        self.assertFalse(vc.verify(p[:-1],".05",CIRCLE,8,proof))
        self.assertFalse(vc.verify(p,".06",CIRCLE,8,proof))
        self.assertFalse(vc.verify(p,".05",CIRCLE,16,proof))
        self.assertFalse(vc.verify(p,".05",CIRCLE,8,dict(proof,upper_mm="0")))
        self.assertFalse(vc.verify(p,".05",CIRCLE,8,None))
        self.assertFalse(vc.verify(p,".05",CIRCLE,8,dict(proof,global_travel=1)))

    def test_three_coupled_and_nonclosing(self):
        x = [.125,-.25,.375, .05,.04,.03, 0,.25,.175, 1.5,1.48,1.51, 50,3, 0,0,0,0]
        points = samples(x,380)
        proof = vc.certify(points,".08",x,8)
        self.assertTrue(vc.verify(points,".08",x,8,proof))
        self.assertEqual(proof["turns"],[1,-2,3])
        self.assertIsNone(vc.certify(points,".08",x,"7.99999999999999999"))
        self.assertIsNone(vc.certify(points,".08",[4]+x[1:],8))

    def test_travel_on_arcs(self):
        # A displaced launch makes the global travel test inconclusive.
        # The first wedge is fixed pointing away from the dangerous phase.
        x = [0,0,.125, .11,0,.05, .5,0,0, 1.5,1,1.5, 40,.5, 0,0,5,0]
        p = samples(x,128)
        proof = vc.certify(p,".1",x,8)
        self.assertTrue(vc.verify(p,".1",x,8,proof))
        self.assertFalse(proof["global_travel"])
        x[0] = .125
        self.assertIsNone(vc.certify(p,100,x,8))

    def test_stationary_and_invalid(self):
        x = [0]*9+[1]*3+[20,1,0,0,0,0]
        proof = vc.certify([(0,0)],0,x,8)
        self.assertTrue(vc.verify([(0,0)],0,x,8,proof))
        self.assertEqual(Q(proof["upper_mm"]),0)
        with self.assertRaises(ValueError):
            vc.certify([],1,x,8)
        with self.assertRaises(ValueError):
            vc.certify([(0,1)],1,x,0)
        with self.assertRaises(ValueError):
            vc.certify([(0,1)],-1,x,8)


if __name__=="__main__":
    unittest.main()
