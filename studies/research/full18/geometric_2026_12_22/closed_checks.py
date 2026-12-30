"""Checks for closed_curves.md. Run as a module from the repository root."""
from fractions import Fraction as Q
from itertools import combinations
import unittest

from research.full18.realizability_2026_12_22.engine.bounds import Rays, arithmetic
from .closed_radial import archived, derivative_check, lower_bound


class CenteredTests(unittest.TestCase):
    def test_scalar_inequalities(self):
        self.assertLess(derivative_check(),Q(".46"))

    def test_flat_plate_positions(self):
        # Independently sample the ordinary strict Snell replay. The analytic
        # inequality is needed for the continuum between these checks.
        ctx=arithmetic(112)
        for first,second in combinations(range(3),2):
            for r1,r2 in ((Q(".07"),Q(".19")),(Q(".19"),Q(".07"))):
                x=[Q(0)]*9+[Q("1.515"),Q("1.51"),Q("1.53"),Q(120),Q(8)]+[Q(0)]*4
                x[3+first],x[3+second]=r1,r2
                x[second]=1
                ray=Rays([(v,v) for v in x],"december",ctx)
                previous=None
                for j in range(65):
                    t=Q(j,128)
                    a,b=ray.trace(ray.orientations(t,t),strict=True)
                    r=a.sq()+b.sq()
                    if previous:
                        self.assertLess(r.h,previous.l)
                    previous=r

    def test_repeated_and_degenerate(self):
        for points in [[(1,2)],[(0,0)]*5,[(-1,0),(1,0)],[(2,0),(0,2),(-2,0)]]:
            self.assertEqual(Q(lower_bound(points)["lower_mm"]),0)
        p=[(0,0),(1,0),(1,0),(0,0),(3,0)]
        bound=Q(lower_bound(p)["lower_mm"])
        self.assertLessEqual(bound,Q(1,2))
        self.assertGreater(bound,Q(".499999"))
        self.assertEqual(bound,Q(lower_bound(p[::-1])["lower_mm"]))

    def test_archived(self):
        rows=list(archived())
        self.assertEqual(len(rows),4)
        for (_,points),value in zip(rows,(2924,3869,7769,5900)):
            self.assertEqual(Q(lower_bound(points)["lower_mm"])*100000//1,value)


if __name__=="__main__":
    unittest.main()
