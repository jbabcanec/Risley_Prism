"""Uniform travel and reach, plus a three-count proof with no speed prior beyond the box."""
from fractions import Fraction as Q
import unittest
from . import extent,inverse,verify
from .test_verify import sample


def chart(k):
    return list(map(Q,[0]*(3-k)+[1]*k+[0]*(3-k)+[".32"]*k+
                    [0]*3+[1]*(3-k)+["1.54"]*k+[190,6,0,0,0,0]))


class Reach(unittest.TestCase):
    def test_intervals(self):
        ctx=verify.arithmetic(96)
        for k,limit in enumerate((34,77,142),start=1):
            x=chart(k)
            self.assertTrue(verify.in_prior(x,"december",ctx))
            box=[(v,v) for v in x]
            def spot():
                ray=verify.Rays(box,"december",ctx)
                return ray.trace(ray.orientations(Q(0),Q(0)),strict=True)
            u,v=spot()
            self.assertGreater(u.l,limit*ctx.S)
            self.assertEqual((v.l,v.h),(0,0))
            for j in range(6-k,6):
                box[j]=(Q(0),x[j])
            u,v=spot()
            self.assertLessEqual(u.l,0)
            self.assertGreater(u.h,limit*ctx.S)
            self.assertEqual((v.l,v.h),(0,0))

    def test_open_neighborhoods(self):
        # Same generic certification path for every count. Give the
        # constructive upper bound directly, never to the exclusion pass.
        for k in range(1,4):
            x=chart(k)
            x[:3]=map(Q,[".98","1.01","1.02"])
            x[14:]=map(Q,[".001","-.002",".2","-.3"])
            T=Q(4,5)
            p=sample(x,T,600)
            e=Q(1)
            z=verify.certify(p,e,x,T)
            self.assertIsNotNone(z)
            w=dict(kind="continuous_v1",count=k,status="FEASIBLE",settings=list(map(str,x)),
                   duration_s=str(T),translation_mm=["0","0"],proof=z,upper_mm=z["upper_mm"])
            p,e,h=inverse._setup(p,e)
            lo,no=inverse._obstructions(p,e)
            self.assertEqual(lo,k)
            if k>1:
                self.assertEqual(no["kind"],"extent")
                span=max(a for a,b in p)-min(a for a,b in p)
                self.assertGreater(span,2*extent.radius(k-1)+4*e)
            self.assertLess(Q(z["upper_mm"]),e)
            result=inverse._result(h,lo,no,w)
            self.assertEqual(result["status"],"MINIMUM")
            self.assertTrue(inverse.verify(p,e,result))
