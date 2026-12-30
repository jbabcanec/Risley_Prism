"""Deterministic tests of the radius and mirror certificates."""
from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction as Q
import json
from random import Random
import unittest

from . import lower


def _all_endpoints(points, eps):
    """Exhaust every boundary and every partner, ignoring the search grid."""
    pts, R, _ = lower._data(points,eps,2)
    for sign in (1,-1):
        rows = [[lower._poly(p,q,sign,R*R) for q in pts] for p in pts]
        times = [lower._START, lower._END]
        for row in rows:
            for f in row:
                times.extend(t for t in lower._roots(f)
                             if lower._cmp(t,lower._START)>=0 and lower._cmp(t,lower._END)<=0)
        if any(all(any(lower._at(f,t)<=0 for f in row) for row in rows) for t in times):
            return True
    return False


class LowerTests(unittest.TestCase):
    def test_one_wedge(self):
        points = [(1,0),(3,0)]
        self.assertIsNone(lower.exclude(points,1,1))
        e = 1-Q(1,10**30)
        c = lower.exclude(points,e,1)
        self.assertEqual(c["kind"],"radial_spread")
        self.assertTrue(lower.verify(points,e,1,c))
        self.assertFalse(lower.verify(points,1,1,c))
        points = [(0,1),(1,0)]
        c = lower.exclude(points,".01",1)
        self.assertEqual(c["kind"],"missing_antipode")
        self.assertTrue(lower.verify(points,".01",1,c))
        self.assertIsNone(lower.exclude([(1,2)],0,1))
        self.assertIsNone(lower.exclude([(0,0)],0,1))
        self.assertIsNone(lower.exclude([(1,0),(-1,0)],0,1))

    def test_reflection_at_exact_threshold(self):
        p = [(0,0),(1,0),(1,2)]
        self.assertIsNone(lower.exclude(p,".5",2))
        e = Q(1,2)-Q(1,10**30)
        c = lower.exclude(p,e,2)
        self.assertTrue(lower.verify(p,e,2,c))
        self.assertFalse(lower.verify(p,".5",2,c))

    def test_mirrors_and_stationary(self):
        for points in [[(0,0)],[(1,1)],[(1,2),(-2,1)],
                       [(3,0),(0,3),(1,1)],[(4,3),(4,-3),(1,0)]]:
            self.assertIsNone(lower.exclude(points,0,2))
        # Rational mirror matrix [(3,4), (4,-3)] / 5.
        p = [(15,0),(9,12),(0,10),(8,-6),(5,0),(3,4)]
        self.assertIsNone(lower.exclude(p,0,2))

    def test_binding(self):
        p = [(1,2),(3,0),(1,-1)]
        c = lower.exclude(p,".4",2)
        self.assertTrue(lower.verify(p[::-1]+p,Q(2,5),2,json.loads(json.dumps(c))))
        self.assertFalse(lower.verify(p+[(0,0)],".4",2,c))
        self.assertFalse(lower.verify(p,".4",1,c))
        for x in ([],[True],[-1],[7],[1,0,1,0]):
            d = deepcopy(c)
            d["charts"][0] = x
            self.assertFalse(lower.verify(p,".4",2,d))
        for args in [([],0,1),(p,0,True),(p,1,3),(p,-1,2),([(0,)],1,2)]:
            with self.assertRaises(ValueError):
                lower.exclude(*args)

    def test_radical_order(self):
        rng = Random(782)
        with localcontext() as ctx:
            ctx.prec = 100
            def number():
                a,s,u,d = rng.randint(-100,100),rng.choice([-1,1]),rng.randint(0,500),rng.randint(1,100)
                return (a,s,u,d),(Decimal(a)+s*Decimal(u).sqrt())/d
            for i in range(1000):
                x,u = number()
                y,v = number()
                self.assertEqual(lower._cmp(x,y),(u>v)-(u<v))
                a,s,b,d = x
                self.assertEqual(lower._cmp(x,(3*a,s,9*b,3*d)),0)
        self.assertEqual(lower._cmp((3,-1,4,1),(0,1,1,1)),0)

    def test_against_exhaustive_partners(self):
        rng = Random(9721)
        for i in range(130):
            p = [(rng.randint(-7,7),rng.randint(-7,7)) for _ in range(rng.randint(1,7))]
            e = Q(rng.randint(0,10),5)
            c = lower.exclude(p,e,2)
            self.assertEqual(c is None,_all_endpoints(p,e))
            if c is not None:
                self.assertTrue(lower.verify(p,e,2,c))


if __name__=="__main__":
    unittest.main()
