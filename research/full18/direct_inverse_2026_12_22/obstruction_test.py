"""Run python -m unittest research.full18.direct_inverse_2026_12_22.obstruction_test."""
from fractions import Fraction as Q
import unittest

from . import obstruction as ob
from .obstruction_examples import sample
from research.full18.window_inverse_2026_12_22 import verify


class Excursions(unittest.TestCase):
    def test_two_active_reachable(self):
        # Common rotation gives a circle by equivariance. Varying the
        # slopes together covers every smaller positive radius by continuity.
        x=list(map(Q,[1,1,0,'.3249','.3249',0,0,0,0,'1.55','1.55',1,200,15,0,0,0,0]))
        ctx=verify.arithmetic(96)
        self.assertTrue(verify.in_prior(x,"december",ctx))
        for t in (1,0):
            box=[(v,v) for v in x]
            box[3]=box[4]=(t*x[3],x[3])
            ray=verify.Rays(box,"december",ctx)
            u,v=ray.trace(ray.orientations(Q(0),Q(0)),strict=True)
            self.assertEqual((v.l,v.h),(0,0))
            if t:
                self.assertGreater(u.l,Q("93.60")*ctx.S)
            else:
                self.assertLessEqual(u.l,0)

    def test_minimum_three(self):
        for m,turn in ((6,'.97'),(8,'.97'),(10,'.97'),(8,'.8')):
            with self.subTest(m=m,turn=turn):
                p,e,x,T=sample(m,turn)
                self.assertLess(max(a*a+b*b for a,b in p),Q("93.1")**2)
                lower=ob.exclude(p,e)
                self.assertIsNotNone(lower)
                self.assertGreaterEqual(lower["trapped"],3)
                upper=verify.certify(p,e,x,T)
                self.assertIsNotNone(upper)
                self.assertLess(Q(upper["upper_mm"]),Q(".16"))
                if m==8 and turn=='.97':
                    self.assertTrue(ob.check(list(reversed(p))+p[:1],e,lower))
                    self.assertFalse(ob.check(p,e,dict(lower,trapped=0)))
                    q=[(a+1234,b-2345) for a,b in p]
                    self.assertEqual(ob.exclude(q,e)["peak_squared"],lower["peak_squared"])

    def test_outer_tangencies(self):
        # Exact touching disks must be joined even across grid cells and
        # on opposite sides of an axis. The core disk is removed.
        p=[(-4,0),(-2,0),(0,0),(2,0),(4,0),(6,0),(6,2)]
        self.assertEqual(ob._peaks(p,1,Q(1),Q(1)),[16,40])
        self.assertEqual(ob._peaks(p,1,Q(0),Q(1)),[4,4,16,16,36,40])
        self.assertIsNone(ob.exclude(p,1))
        self.assertIsNone(ob.exclude([(93,0),(-93,0),(0,93),(0,-93)],1))
