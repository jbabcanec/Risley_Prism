"""Whole-prior curvature inequalities and exact polygon witnesses."""
from fractions import Fraction as Q
from itertools import product
import unittest
from random import Random

from . import convexity as cv,hull,solve
from .test_verify import ARC, sample


class OneActive(unittest.TestCase):
    def test_uniform_inequalities(self):
        self.assertTrue(cv.check())
        b=cv.bounds()
        self.assertTrue(b["g"].second < Q(".236"))
        self.assertTrue(b["j"].second < Q(".787"))

    def test_equality_is_strict(self):
        q=[(x,y) for x in (-2,0,2) for y in (-2,0,2)]
        d=hull.exclude(q,1)
        self.assertTrue(hull.verify(q[::-1],1,d))
        self.assertEqual(Q(d["strict_error_lower_squared"]),1)
        self.assertIsNone(hull.exclude(q,1+Q(1,10**80)))
        self.assertFalse(hull.verify(q,1,dict(d,point=0)))
        self.assertFalse(hull.verify(q+[(5,0)],1,d))
        r=solve.decide(q,1,".1",1,budget=0)
        self.assertEqual(r["reason"],"convexity")
        self.assertTrue(solve.verify(q,1,".1",1,r))
        self.assertFalse(solve.verify(q,1,".1",2,r))
        self.assertEqual(solve.decide(q,1,".1",2,budget=0)["status"],"UNKNOWN")

    def test_oblique_large_translation(self):
        a=Q(1,10**30)
        def f(x,y):
            return (10**50+a*(3*x-4*y),-10**60+a*(4*x+3*y))
        p=[f(*t) for t in product((-2,2),repeat=2)]+[f(0,0)]
        self.assertTrue(hull.verify(p,a*5,hull.exclude(p,a*5)))
        self.assertIsNone(hull.exclude(p,a*5+Q(1,10**80)))
        self.assertIsNone(hull.exclude([f(i,i) for i in (-1,0,1)],0))

    def test_all_slots_random_alignment(self):
        rng=Random(111)
        tested=0
        for j in range(3):
            for _ in range(6):
                n=24
                x=[Q(0)]*18
                x[j]=Q(rng.randrange(-6,7),7)
                x[3+j]=Q(rng.randrange(1,3249),10000)
                x[6+j]=Q(rng.randrange(-49,50),100)
                x[9:12]=[Q(rng.randrange(1001,1551),1000) for _ in range(3)]
                x[12:14]=[Q(rng.randrange(20,201)),Q(15)]
                x[14:16]=[Q(rng.randrange(-34,35),1000) for _ in range(2)]
                x[16:]=[Q(rng.randrange(-50,51),10) for _ in range(2)]
                p=sample(x,1,n)
                # The exact rays are within 10^-15 mm of these samples.
                self.assertIsNone(hull.exclude(p,"1e-15"))
                tested+=1
        self.assertEqual(tested,18)

    def test_near_index_one_and_flat_slopes(self):
        for j in range(3):
            x=list(map(Q,ARC))
            x[:12]=[Q(0)]*9+[Q(1)]*3
            x[j]=1
            x[j+3]=Q(1,10**5)
            x[j+9]=1+Q(1,10**6)
            x[14:]=list(map(Q,["0.033","-0.029","5","-5"]))
            self.assertIsNone(hull.exclude(sample(x,1,16),"1e-18"))
