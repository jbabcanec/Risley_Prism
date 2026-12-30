"""Proof boundary, clock normalization, interval propagation, end-to-end checks."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import permutations, product
import json
from math import inf
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import Problem, load, solve, verify
from . import cover
from .bounds import arithmetic, domain, in_prior, Rays
from .proof import witness
from .rotations import rotations


class TestDecision(unittest.TestCase):
    def test_saved_wide_receipt(self):
        here = Path(__file__).resolve().parent
        p = load(here/"example.json")
        r = json.loads((here/"example_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(verify(p,r))
        r["certificate"]["timestamps"][1] = "0"
        self.assertFalse(verify(p,r))

    def test_october_native_replay(self):
        from . import october
        p = Problem([[1,0],[1,0]],0,prior="october",mode="grid")
        result = october.decide(p)
        r = dict(format="wedge-scan-1",status="YES",margin_mm="0",problem_sha256=p.stamp,
                 certificate=dict(kind="october",proof=result))
        self.assertTrue(verify(p,r))
        r["status"] = "NO"
        self.assertFalse(verify(p,r))
        with self.assertRaises(ValueError):
            october.decide(Problem(p.points,0,mode="grid"))

    def checked(self,p,status,**kwargs):
        r = json.loads(json.dumps(solve(p,**kwargs)))
        self.assertEqual(r["status"],status,r.get("run"))
        self.assertEqual(verify(p,r,margin=kwargs.get("margin",0)),status!="UNKNOWN")
        return r

    def test_flat_zero_and_ties(self):
        self.checked(Problem([],0),"YES")
        p = Problem([[-5,0],[-3,0]],1,times=[-2,-2])
        r = self.checked(p,"YES")
        self.assertEqual(r["certificate"]["max_error_upper_mm"],"1")
        other = Problem(p.points,1-Q(1,10**40),times=p.times)
        self.assertFalse(verify(other,r))
        self.checked(other,"NO")
        for mode in ("free","grid"):
            self.checked(Problem([[0,0]]*2,.1,deadline=0,mode=mode),"NO")
        self.checked(Problem([[0,0]]*2,.1,times=[0,0],deadline=0),"YES")

    def test_data_contract(self):
        with TemporaryDirectory() as tmp:
            a = Path(tmp)/"a.json"
            b = Path(tmp)/"b.csv"
            a.write_text('{"observations":[[0.12345678901234567891,2]],'
                         '"epsilon":0,"timestamps":["1/7"]}')
            b.write_text("x_mm,y_mm,time_s\n0.12345678901234567891,2,1/7\n")
            p = load(a)
            self.assertEqual(p,load(b,epsilon=0))
            self.assertEqual(p.points[0][0],Q(12345678901234567891,10**20))
            a.write_text('{"epsilon":1,"epsilon":2,"observations":[]}')
            with self.assertRaises(ValueError):
                load(a)
        for bad in ({"times":[]},{"times":[0],"ordered":False},{"epsilon":-1},
                    {"ticks":[1]},{"times":[-1],"deadline":1},{"ticks":[0],"mode":"free"}):
            with self.assertRaises(ValueError):
                Problem([[0,0]],**({"epsilon":0}|bad))

    def test_grid_and_shuffling(self):
        p = Problem([(0,0)]*3,0,ticks=[0,2,5],deadline=2,ordered=False)
        self.assertEqual(p.slots,(0,Q(4,5),2))
        self.assertTrue(p.legal_times([2,0,Q(4,5)]))
        self.assertFalse(p.legal_times([0,1,2]))
        self.assertFalse(p.legal_times([0,0,0]))
        self.checked(p,"YES")
        q = Problem(p.points,0,mode="grid")
        self.assertEqual(q.slots[-1],Q(2,7))
        self.assertFalse(q.legal_times([Q(2,7),0,Q(1,7)]))
        self.checked(Problem([[0,0]],0,mode="grid"),"YES")

    def test_disjoint_verdicts_and_tampering(self):
        p = Problem([[0,0],[1,0]],0,deadline=1)
        r = self.checked(p,"RELAXED",margin=".5",uncapped=True)
        self.assertFalse(verify(p,r))
        r["status"] = "YES"
        self.assertFalse(verify(p,r,margin=".5"))
        a = Problem([[5,0]],0)
        r = self.checked(a,"YES")
        for field,value in (("gap_mm","0"),("r3","1"),("bx_mm","4"),("n1","2")):
            bad = deepcopy(r)
            bad["certificate"]["scanner"][field] = value
            self.assertFalse(verify(a,bad))
        r["certificate"]["timestamps"] = ["-1"]
        self.assertFalse(verify(a,r))
        b = Problem([[0,0],[78,0]],".01",deadline="1/10000")
        r = self.checked(b,"NO")
        r["certificate"]["rows"] = [0,0]
        self.assertFalse(verify(b,r))

    def test_outer_exhaustion_and_budget(self):
        p = Problem([[197,0],[-197,0]],".01")
        r = self.checked(p,"NO",numeric=False,seconds=15)
        cert = r["certificate"]
        self.assertEqual(cert["kind"],"cover")
        self.assertGreater(cert["visited"],1)
        self.assertEqual(2*cert["cuts"]-1,cert["visited"])
        cert["visited"] -= 1
        self.assertFalse(verify(p,r))
        self.checked(p,"UNKNOWN",boxes=2,numeric=False)
        self.checked(Problem([[8,9]],0),"UNKNOWN",seconds=0)
        with self.assertRaises(ValueError):
            solve(p,uncapped=True)
        for kw in ({"times":[0,1]},{"mode":"grid","ordered":False},
                   {"deadline":10},{"ordered":False},{"ordered":False,"deadline":10}):
            self.checked(Problem([[210,0],[0,0]],0,**kw),"NO",numeric=False)

    def test_inner_probes_and_ordered_outer(self):
        # Build observations at the exact center of the outer hardware box.
        ctx = arithmetic(96)
        x = tuple((a+b)/2 for a,b in domain("december",ctx))
        rays = Rays([(v,v) for v in x],"december",ctx)
        pos = rays.trace(rays.orientations(0,0),strict=True)
        row = tuple(Q(v.l+v.h,2*ctx.S) for v in pos)
        for kw in ({"times":[0,1]},{"mode":"grid","ordered":False},
                   {"deadline":1},{"ordered":False,"deadline":1}):
            p = Problem([row,row],".001",**kw)
            self.checked(p,"YES",numeric=False,boxes=1)
        x = list(x)
        x[3],x[6],x[13],x[16] = Q(".3"),Q(0),Q(".5"),Q(5)
        p = Problem([[0,0]],1000,times=[0])
        self.assertTrue(in_prior(x,p.prior,ctx))
        self.assertIsNone(witness(p,x,[0]))  # nonpositive flight despite huge allowance

    def test_guaranteed_short_horizon(self):
        p = Problem([(0,0),(78,0)],".01",deadline=Q(40000,7),ordered=False)
        r = self.checked(p,"YES",construct=True,seconds=0)
        self.assertEqual(r["run"]["stage"],"rational_construction")
        self.assertEqual(r["certificate"]["timestamps"][0],"0")

    def test_three_wedge_uniform_bounds_and_construction(self):
        from .wide_proof import verify as prove
        margin,reach,deriv,common = prove()
        self.assertGreater(margin,0)
        self.assertGreater(reach,162**2)
        self.assertLess(deriv,100**2)
        self.assertLess(common,114**2)
        pts = [(0,0),(162,0),(0,162),(-162,0),(0,-162),(0,0),(1,1),(1,1)]
        limit = (len(pts)-1)*Q(80002,7)
        for p in (Problem(pts,".01",deadline=limit),
                  Problem([[162,0],[0,0]],"1e-22",ordered=False)):
            r = self.checked(p,"YES",construct=True,seconds=0)
            self.assertEqual(r["run"]["stage"],"rational_construction")
        self.checked(Problem(pts,".01",deadline=limit-1),"UNKNOWN",construct=True,seconds=0)
        self.checked(Problem([[163,0]],".01"),"UNKNOWN",construct=True,seconds=0)

    def test_dense_match_against_permutation(self):
        ctx = arithmetic(80)
        slots = tuple(range(3))
        bands = [((i*ctx.S,i*ctx.S),(0,0)) for i in slots]
        for indices in product([(0,0),(1,1),(0,1),(1,2),(0,2)],repeat=3):
            positions = [(ctx.iv(a,b),ctx.iv(0)) for a,b in indices]
            match = cover._stream_match(positions,slots,bands,inf,False)
            allowed = {perm for perm in permutations(slots)
                       if all(indices[k][0]<=i<=indices[k][1] for i,k in enumerate(perm))}
            if allowed:
                self.assertIn(match,allowed)
            else:
                self.assertIsNone(match)

    def test_rotation_reanchoring(self):
        base = Q(10**50,7)
        times = tuple(base-Q(i//2,23) for i in range(63))
        box = domain("december",arithmetic(80))
        x = [(l,l) for l,h in box]
        for sequence in (times,times+(Q(2,3),),times[:1]):
            low = Rays(x,"december",arithmetic(80))
            high = Rays(x,"december",arithmetic(180))
            for t,angles in zip(sequence,rotations(low,sequence),strict=True):
                for wide,fine in zip(angles,high.orientations(t,t),strict=True):
                    for a,b in zip(wide,fine):
                        self.assertLessEqual(a.l << 100,b.l)
                        self.assertGreaterEqual(a.h << 100,b.h)

    def test_numeric_to_receipt(self):
        try:
            import numpy as np
            from .fit import forward
            from .test_fast_disk import pattern
        except ImportError:
            self.skipTest("optional floating dependencies unavailable")
        x = [1.12,-.45,2.09,.125,.098,.061,.02,-.035,.044,
             1.47,1.51,1.40,117.,7.,.014,-.011,1.,-.3]
        t = np.arange(200)/20
        y = forward(x,t)
        self.checked(Problem(y,.01,times=t,prior="october"),"YES")
        self.checked(Problem(y,.01,mode="grid",deadline=9.95),"YES")
        self.checked(Problem(forward(x,t+.0005*np.sin(8*t)),.01,deadline=9.95),"YES")
        self.checked(Problem(pattern(200)*1.6,.01,deadline=2400),"YES")
        self.checked(Problem(pattern(200),.01,ordered=False),"YES")


if __name__ == "__main__":
    unittest.main()
