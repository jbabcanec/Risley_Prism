"""Scope, replay and deterministic invariants for the full box search."""
from fractions import Fraction as Q
import unittest
from copy import deepcopy
from itertools import product
from . import solve as s
from .test_verify import COUPLED,sample


class Inversion(unittest.TestCase):
    def test_translation_duplicates_tangency(self):
        # At contact the disk union is connected. A stationary scan works.
        for a,b in [(0,0),(Q(-84,13),Q(10**20))]:
            p=[(a+2,b),(a,b),(a,b)]
            for k in (1,2,3):
                q=s.decide(p,1,".001",k,budget=None)
                self.assertEqual(q["status"],"YES")
                self.assertTrue(s.verify(p[::-1],1,".001",k,q))
                self.assertLessEqual(Q(q["upper_mm"]),Q("1.001"))
                bad=deepcopy(q)
                bad["translation_mm"][1]="999"
                self.assertFalse(s.verify(p,1,".001",k,bad))
                self.assertFalse(s.verify(p,1,".002",k,q))
            self.assertEqual(s.counts(p,1,".001")["status"],"MINIMUM")

    def test_disconnected(self):
        for k in (1,2,3):
            p=[(-1,0),(1,0)]
            q=s.decide(p,".999",".002",k,budget=None)
            self.assertTrue(s.verify(p,".999",".002",k,q))
            self.assertEqual(q["status"],"NO")
            self.assertFalse(s.verify(p,1,".002",k,q))

    def test_budget(self):
        p=[(i,0) for i in range(5)]
        q=s.decide(p,1,".01",budget=0)
        self.assertEqual(q["status"],"UNKNOWN")
        self.assertFalse(s.verify(p,1,".01",3,q))
        self.assertEqual(s.counts(p,1,".01",budget=2)["status"],"UNKNOWN")

    def test_outer_cover_keeps_realizable_sets(self):
        # Perturb every native field and include a general open trajectory.
        u=COUPLED
        ctx=s.arithmetic(95)
        for n in (1,2,8,16):
            b=tuple((x-Q("0.001"),x+Q("0.001")) for x in u)
            y=[(x+25,y-70) for x,y in sample(u,1,32)]
            self.assertEqual(s._outer(b,ctx,n,y,Q(2),None),"KEEP")

    def test_outer_excludes(self):
        ctx=s.arithmetic(80)
        box=tuple((v,v) for v in COUPLED)
        self.assertEqual(s._outer(box,ctx,4,[(0,0),(500,0)],Q(1),None),"NO")
        for k in (1,2,3):
            self.assertEqual(len(list(s._roots(k,Q(8)))),3 if k<3 else 1)

    def test_connected(self):
        self.assertTrue(s._connected([(Q(0),Q(0))],0))
        self.assertFalse(s._connected([(Q(0),Q(0)),(Q(0),Q(1))],0))
        for x,y in product(range(-4,5),repeat=2):
            self.assertEqual(s._connected([(Q(0),Q(0)),(Q(x),Q(y))],Q(1)),x*x+y*y<=4)

    def test_reject_bad_inputs(self):
        for p,e,g,k in [([],0,1,1),([(1,2)],-1,1,1),([(1,2)],0,0,2),([(1,2)],0,1,4)]:
            with self.assertRaises(ValueError):
                s.decide(p,e,g,k)
