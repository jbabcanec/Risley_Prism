from fractions import Fraction as Q
from unittest.mock import patch
from copy import deepcopy
import unittest,json
from . import inverse,extent,solve
from .test_verify import sample,COUPLED


class ExactTolerance(unittest.TestCase):
    def test_extent_streams(self):
        for k in (1,2,3):
            r=extent.radius(k)
            self.assertIsNone(extent.exclude(iter([(0,0),(3*r/2,0)]),"0",k))
            pts=[(0,0),(2*r+1,0)]
            receipt=extent.exclude(iter(pts),"0",k)
            self.assertTrue(extent.check(iter(pts),"0",k,receipt))
            with self.assertRaises(ValueError):
                extent.exclude(pts,"-1",k)

    def test_stationary(self):
        # The rational x-momentum and axial momentum determine a tilted exit.
        x=list(map(Q,extent.FIXED))
        p,z=Q(64,1025),Q(1023,1025)
        self.assertEqual(p*p+z*z,1)
        self.assertEqual(p,(x[11]-z)*x[5])
        self.assertEqual(x[12]*p/z,extent.SPOT[0])
        self.assertTrue(z-x[5]*p>0)
        for pts,e in [([(3,7)],0),([(5,1),(5,-1)],1),([(0,0),(3,0),(0,4)],Q(5,2))]:
            d=inverse.recover(pts,e,discover=False)
            self.assertEqual((d["status"],d["upper_count"]),("MINIMUM",1))
            self.assertTrue(inverse.verify(pts,e,json.loads(json.dumps(d))))
            d["witness"]["settings"][3]=1
            self.assertFalse(inverse.verify(pts,e,d))

    def test_extent_and_connectivity(self):
        for k in (1,2,3):
            self.assertLess(extent.radius(k),(51,105,197)[k-1])
        for endpoint,k in [(120,2),(230,3),(410,None)]:
            pts=[(i,0) for i in range(0,endpoint+1,2)]
            d=inverse.recover(pts,1,discover=False)
            self.assertEqual(d["lower_count"],k)
            self.assertEqual(d["exclusion"]["kind"],"extent")
            self.assertTrue(inverse.verify(pts,1,d))
            self.assertFalse(inverse.verify(pts,2,d))
            self.assertFalse(inverse.verify(pts[:-1],1,d))
        self.assertEqual(inverse.recover([(1,1),(2,3)],0,discover=False)["status"],"NO")

    def test_zero_work_preserves_unknown(self):
        pts=[(i,0) for i in range(5)]
        r=inverse.recover(pts,1,discover=False)
        self.assertEqual(r["status"],"UNKNOWN")
        self.assertFalse(inverse.verify(pts,1,r))

    def test_diagonal_fairness_and_no_gap_leakage(self):
        pts=[(i,0) for i in range(5)]
        calls=[]
        def unresolved(p,e,g,k,budget):
            calls.append((e,g,k,budget))
            # Simulate two answers that each prove nothing at the query.
            return {"status":"YES" if e==1 else "NO"}
        with patch.object(solve,"decide",side_effect=unresolved):
            r=inverse.recover(pts,1,discover=False,rounds=3)
        self.assertEqual(r["status"],"UNKNOWN")
        for k in (1,2,3):
            for j in range(3):
                g=Q(1,2**(j+1))
                self.assertEqual([b for e,a,h,b in calls if e==1 and a==g and h==k],
                                  [8<<i for i in range(3-j)])
                self.assertIn((1-g,g,k,8),calls)

    def test_recovered_motion(self):
        # Exercise assembly without importing a numerical proposal engine.
        p=sample(COUPLED,1,400)
        e=Q(".5")
        z=inverse.window.certify(p,e,COUPLED,1)
        self.assertIsNotNone(z)
        _,_,h=inverse._setup(p,e)
        w=dict(kind="continuous_v1",count=3,status="FEASIBLE",
               settings=list(map(str,COUPLED)),duration_s="1",translation_mm=["0","0"],
               proof=z,upper_mm=z["upper_mm"])
        d=inverse._result(h,1,None,w)
        self.assertTrue(inverse.verify(p,e,d))
        wrong=deepcopy(d)
        wrong["status"]="MINIMUM"
        self.assertFalse(inverse.verify(p,e,wrong))
        wrong=deepcopy(d)
        wrong["witness"]["translation_mm"][1]="10"
        self.assertFalse(inverse.verify(p,e,wrong))
        self.assertFalse(inverse.verify(p,".4",d))
        self.assertTrue(inverse.verify(p[::-1]+p,e,d))
