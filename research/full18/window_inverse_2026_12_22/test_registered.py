"""Registration properties on analytic arcs, arbitrary shifts and strict guards."""
from copy import deepcopy
from fractions import Fraction as Q
import json
import unittest

from . import registered as reg
from . import verify as window
from .test_verify import ARC, COUPLED, reverse, sample

STATIC = [0]*9+[1]*3+[20,1,0,0,0,0]


class RegistrationTests(unittest.TestCase):
    def test_open_arc_free_translation(self):
        duration = Q(1,2)
        cloud = sample(ARC,duration,11)
        for dx,dy in ((3,-5),(Q(-247,3),Q(19,2))):
            pts = [(x+dx,y+dy) for x,y in cloud]
            d = reg.decide(pts,".02",ARC,duration,".05")
            self.assertEqual(d["status"],"YES")
            self.assertTrue(reg.verify(pts[::-1]+pts[:2],".02",ARC,duration,".05",d))
            self.assertLessEqual(Q(d["sampling"]["error_mm"]),Q(".05")/4)
            self.assertLessEqual(Q(d["upper_mm"]),Q(".07"))
            # Independently replay the returned rational shift against the
            # continuous trajectory using curvature and chord envelopes.
            u,v = map(Q,d["translation_mm"])
            unshifted = [(x-u,y-v) for x,y in pts]
            self.assertIsNotNone(window.certify(unshifted,".07",ARC,duration))

    def test_coupled_reverse(self):
        h = Q(1,4)
        pts = [(a-9,b+4) for a,b in sample(COUPLED,h,32)]
        for x in (COUPLED,reverse(COUPLED,h)):
            d = reg.decide(pts,".07",x,h,".23")
            self.assertEqual(d["status"],"YES")
            self.assertTrue(reg.verify(pts,".07",x,h,".23",d))
            far = pts+[(200,200)]
            bad = reg.decide(far,".07",x,h,".23")
            self.assertEqual(bad["status"],"NO")
            self.assertTrue(reg.verify(far,".07",x,h,".23",bad))

    def test_radical_rounding(self):
        pts = [(0,0),(2,0),(1,2)]
        d = reg.decide(pts,"1.3",STATIC,3,".1")
        self.assertEqual(d["status"],"YES")
        self.assertGreater(Q(d["rounding_mm"]),0)
        self.assertLessEqual(Q(d["rounding_mm"]),Q(1,40))
        self.assertTrue(reg.verify(pts,"1.3",STATIC,3,".1",d))
        u,v = map(Q,d["translation_mm"])
        for x,y in pts:
            self.assertLessEqual((x-u)**2+(y-v)**2,Q(d["upper_mm"])**2)
        cap = reg.decide(pts,"1.3",STATIC,3,".1",max_pairs=0)
        self.assertEqual(cap["status"],"UNKNOWN")
        self.assertFalse(reg.verify(pts,"1.3",STATIC,3,".1",cap))

    def test_gap_boundary_and_empty_set(self):
        # Exact optimum = 1. The finite test has radius eps+eta/2.
        pts = [(-1,0),(1,0)]
        gap = Q(1,10**35)
        for e,status in [(1-gap,"NO"),(1-gap/2,"YES"),(Q(1),"YES")]:
            d = reg.decide(pts,e,STATIC,1,gap,max_nodes=None,max_pairs=None,max_depth=None)
            self.assertEqual(d["status"],status)
            self.assertTrue(reg.verify(pts,e,STATIC,1,gap,d))
        empty = reg.decide([],1,STATIC,1,1)
        self.assertEqual(empty["status"],"NO")
        self.assertTrue(reg.verify([],1,STATIC,1,1,empty))

    def test_rational_near_slope_cap(self):
        # The inward dyadic value at 180 bits is legal but may exceed
        # the initial 88-bit inward enclosure. Registration is stationary.
        ctx = reg.arithmetic(180)
        x = STATIC.copy()
        x[5] = Q(ctx.rad.l,ctx.S)
        x[11] = Q(3,2)
        d = reg.decide([(2,3)],0,x,1,".01")
        self.assertEqual(d["status"],"YES")
        self.assertTrue(reg.verify([(2,3)],0,x,1,".01",d))

    def test_guard_and_limits(self):
        x = [Q(1,8),0,0, Q(".11"),0,0, Q(1,2),0,0,
             Q("1.5"),1,1, 40,Q(1,2), 0,0,5,0]
        for settings,h,kwargs in ((x,7,dict(max_depth=10)),(ARC,2,dict(max_nodes=1)),
                                  (ARC,2,dict(max_depth=0)),([4]+ARC[1:],2,{})):
            d = reg.decide([(0,0)],99,settings,h,1,**kwargs)
            self.assertEqual(d["status"],"UNKNOWN")
            self.assertFalse(reg.verify([(0,0)],99,settings,h,1,d))
        for e,t,g in ((1,0,1),(1,2,0),(-1,2,1)):
            with self.assertRaises(ValueError):
                reg.decide([(0,0)],e,ARC,t,g)
        with self.assertRaises(ValueError):
            reg.decide([(0,0)],0,ARC,1,1,max_pairs=True)

    def test_binding(self):
        pts = [(1,2)]
        d = json.loads(json.dumps(reg.decide(pts,0,STATIC,Q(4,7),".1")))
        self.assertTrue(reg.verify(pts,0,STATIC,Q(4,7),".1",d))
        self.assertFalse(reg.verify(pts,0,STATIC,Q(5,7),".1",d))
        self.assertFalse(reg.verify(pts,0,STATIC,Q(4,7),".2",d))
        self.assertFalse(reg.verify([(0,2)],0,STATIC,Q(4,7),".1",d))
        for key,x in (("status","NO"),("translation_mm",["0","0"]),("upper_mm","0")):
            self.assertFalse(reg.verify(pts,0,STATIC,Q(4,7),".1",dict(d,**{key:x})))
        z = deepcopy(d)
        z["sampling"]["nodes"] = True
        self.assertFalse(reg.verify(pts,0,STATIC,Q(4,7),".1",z))


if __name__=="__main__":
    unittest.main()
