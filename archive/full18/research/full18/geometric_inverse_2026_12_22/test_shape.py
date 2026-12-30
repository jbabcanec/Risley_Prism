from itertools import combinations
from fractions import Fraction as Q
import unittest
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import json
import numpy as np
from research.full18.window_inverse_2026_12_22 import inverse
from . import shape,shape_multijet as mj,shape_battery as battery


class Shape(unittest.TestCase):
    def test_support_conditions(self):
        for n in combinations((-9,-4,-2,1,5,7),3):
            h=shape._h(n)
            self.assertEqual(np.gcd.reduce(h),1)
            c=shape._support(tuple(h),7)
            self.assertLess(abs(c.sum(axis=1)-1).max(),1.e-12)
            self.assertLess(abs(c.imag@np.array(n)).max(),1.e-12)
            self.assertLessEqual(np.max(np.abs(np.angle(c))@np.abs(h)),np.pi+1.e-12)

    def test_intrinsic_symmetries(self):
        # A phase shift and time reversal only relabel the forward orbit.
        k=(2,-3,5)
        c=np.array([1+3j,-2+.7j,1.4+.1j])
        z=shape._basis(k,433)@c
        w=shape._basis(tuple(-np.array(k)),433)@(c*shape._basis(k,433)[19])
        self.assertLess(abs(w-z[(19-np.arange(433))%433]).max(),1.e-12)

    def test_normal_rows(self):
        k=(2,-3,5)
        c=np.array([1+3j,-2+.7j,1.4+.1j])
        B=shape._basis(k,251)
        z=B@c
        v=B@(1j*np.asarray(k)*c)
        tree=shape.cKDTree(shape._xy(z))
        A,d,dist=shape._rows(z,v,v[:,None],z,tree)
        # The infinitesimal perturbation along the tangent is a null column.
        self.assertLess(np.max(abs(A)),1.e-12)
        self.assertLess(np.max(abs(d)),1.e-12)
        self.assertLess(np.max(dist),1.e-12)

    def test_shuffle_and_duplicates(self):
        p=shape._xy(4*np.exp(1j*np.arange(240)*shape.TAU/240))+[104,-6]
        a=shape.recover(p,.1,counts=(1,))
        b=shape.recover(np.vstack((p[::-1],p[::3])),.1,counts=(1,))
        self.assertEqual(a,b)
        self.assertLess(a[1]["score"],.1)
        self.assertLess(np.linalg.norm(np.array(a[1]["shift"])-[104,-6]),.001)

    def test_absolute_length_scale(self):
        p=shape._xy(2*np.exp(1j*np.arange(100)*shape.TAU/100))
        self.assertRaises(ValueError,shape.recover,p,-.1)
        self.assertRaises(ValueError,shape.recover,p[:2],1.)
        self.assertRaises(ValueError,shape.recover,p,1.,counts=(0,))

    def test_multijet_rank(self):
        results=dict(mj.report())
        self.assertEqual(len(results),7)
        self.assertEqual([t[1] for t in results.values()],[11,10,9,14,14,13,16])
        for slots,(n,r,b,a) in results.items():
            self.assertEqual(n,len(slots)-1)
            self.assertNotEqual(b*a % mj.ref.P,0)
            self.assertEqual(mj.dimension(slots,r,n),(n+2)*r)
            self.assertEqual(mj.dimension(slots,r+1,n),(n+2)*(r+1)-1)
        self.assertGreater(mj.dimension((1,2,3),8,2),mj.dimension((1,2),8,2))
        self.assertGreater(mj.dimension((1,2,3),15,1),mj.dimension((1,2),15,1))
        self.assertGreater(mj.dimension((2,3),6,1),mj.dimension((1,),6,1))

    def test_frozen_continuous_counts(self):
        data=json.loads(battery.SCORES.read_text(encoding="utf-8"))
        self.assertEqual(data["hashes"],battery.source_hashes())
        results=[]
        for (meta,p,_,_),r in zip(battery.subjects(),data["records"],strict=True):
            self.assertEqual(meta["point_hash"],r["point_hash"])
            points,e,h=inverse._setup(p,battery.EPS)
            lo,no=inverse._obstructions(points,e)
            k=min(int(k) for k,t in r["trials"].items() if t["witness"])
            w=r["trials"][str(k)]["witness"]
            proof=inverse._result(h,lo,no,dict(w,kind="continuous_v1"))
            self.assertTrue(inverse.verify(points,e,proof))
            self.assertEqual(k,meta["source_count"])
            def turns(d):
                t=tuple(sorted(Q(d["duration_s"])*Q(x) for x in d["settings"][:3] if Q(x)))
                return min(t,tuple(-v for v in t[::-1]))
            self.assertEqual(turns(w),turns(r["source"]))
            self.assertLess(Q(w["upper_mm"]),Q(".054518"))
            results.append((k,lo))
        self.assertEqual(sorted(results),[(1,1)]*6+[(2,2)]*6+[(3,2)]*6)
