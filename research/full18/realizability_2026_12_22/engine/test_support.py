"""End-to-end tests for proof-preserving reduction and traversal repair."""
from copy import deepcopy
from fractions import Fraction as Q
import unittest

from . import Problem, solve, verify
from .proof import witness
from .guard_bounds import COST, MAX_H2, repair, verify as verify_guards
from .support import select, restrict, extend


class SupportTests(unittest.TestCase):
    def test_guard_constants(self):
        self.assertTrue(verify_guards())
        x = [Q(0)]*3+[Q(".2")]*3+[Q(0)]*3+[Q("1.5")]*3+[100,5,0,0,0,0]
        for g in map(Q,(".5","3.749999","3.75","15")):
            x[13] = g
            self.assertEqual(repair(x,0),tuple(x))
            z = repair(x,MAX_H2)
            self.assertEqual(z[13]>g,g<Q(15,4))
            self.assertEqual(z[4]<x[4],g>=Q(15,4))
            self.assertLess(z[5],x[5])
        with self.assertRaises(ValueError):
            repair(x,MAX_H2+1)

    def test_missing_guard_at_interior_time(self):
        # The first prism exit overtakes the next entrance at t=0.
        # Tiny rotation on each side restores positive travel. Every n=1
        # interface has zero kick. All three spot values are exactly (5,0).
        x = [1,0,0,Q(".1"),0,0,0,0,0,1,1,1,100,Q(".5"),0,0,5,0]
        h = Q(1,100000)
        p = Problem([[5,0]]*3,".001",times=[-h,0,h])
        cert = witness(restrict(p,[0,2]),x,[-h,h])
        self.assertIsNotNone(cert)
        self.assertIsNone(witness(p,x,p.times))
        fixed = extend(p,cert,(2*h)**2)
        self.assertIsNotNone(fixed)
        self.assertGreater(Q(fixed["scanner"]["gap_mm"]),Q(".5"))

    def test_densely_sampled_clock(self):
        n = 1001
        p = Problem([[0,0]]*n,0,mode="grid",deadline=".001")
        ids,h2,loss = select(p,".01")
        self.assertLess(len(ids),100)
        self.assertEqual(COST*h2,loss)
        ts = p.slots
        q = restrict(p,ids)
        self.assertEqual(q.times,tuple(ts[i] for i in ids))
        self.assertEqual(q.mode,"timed")
        self.assertEqual((ids[0],ids[-1]),(0,n-1))
        for a,b in zip(ids,ids[1:]):
            if b>a+1:
                self.assertLessEqual((ts[b]-ts[a])**2,h2)
        self.assertEqual(len(select(p,0)[0]),n)

    def test_receipts_for_compressed_search(self):
        p = Problem([(210,0)]*30,.01,times=[0]*30)
        r = solve(p,compress=True,numeric=False)
        self.assertEqual(r["status"],"NO")
        self.assertEqual(r["certificate"]["kind"],"support")
        self.assertTrue(verify(p,r))
        bad = deepcopy(r)
        bad["certificate"]["rows"] = [True]
        self.assertFalse(verify(p,bad))
        bad = deepcopy(r)
        bad["certificate"]["proof"]["status"] = "YES"
        self.assertFalse(verify(p,bad))
        self.assertEqual(solve(p,compress=True,numeric=False,boxes=0)["status"],"UNKNOWN")
        with self.assertRaises(ValueError):
            solve(Problem([[0,0]],.01),compress=True)

    def test_strict_clock_and_full_positive_replay(self):
        # Scanner at the root center. All angular velocities are zero.
        from .bounds import arithmetic, domain, Rays
        ctx=arithmetic(96)
        mid = [(a+b)/2 for a,b in domain("december",ctx)]
        rays = Rays([(a,a) for a in mid],"december",ctx)
        point = [Q(z.l+z.h,2*ctx.S) for z in rays.trace(rays.orientations(0,0),strict=True)]
        p = Problem([point]*200,".001",deadline=".0001",mode="grid")
        r = solve(p,compress=True,numeric=False,margin=".01",boxes=1)
        self.assertEqual(r["status"],"YES")
        self.assertEqual(r["run"]["stage"],"support")
        self.assertLess(r["run"]["support_rows"],200)
        self.assertEqual(tuple(map(Q,r["certificate"]["timestamps"])),p.slots)
        self.assertTrue(verify(p,r,margin=".01"))
        self.assertFalse(verify(p,r,margin=0))


if __name__=="__main__":
    unittest.main()
