"""Reproducible synthetic checks, independent of the archived battery."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

from fractions import Fraction as Q
from copy import deepcopy
import unittest

import numpy as np
from scipy.spatial import cKDTree

from research.full18.geometric_inverse_2026_12_22 import landmarks,free
from . import sensor


def source(k):
    x=np.zeros(18)
    x[9:12]=1.
    ids=np.array([2,0,1])[:k]
    x[ids]=[.51,-1.43,2.84][:k]
    x[3+ids]=[.050,.044,.052][:k]
    x[6+ids]=[.31,.22,-.17][:k]
    x[9+ids]=[1.51,1.47,1.5][:k]
    x[12:]=[100.,8.,.003,-.005,.24,-.51]
    return x


def mask(k):
    q=landmarks.snell.forward(source(k),np.linspace(0,1,18001))
    p=np.rint(q*20).astype(int)
    pixels=np.unique(p,axis=0)
    return [(Q(int(x),20),Q(int(y),20)) for x,y in pixels],{"mm_per_pixel":"1/20"}


class StrokeChecks(unittest.TestCase):
    def test_unordered_ridge(self):
        points,meta=mask(3)
        a=sensor.guide(points,meta)
        b=sensor.guide(points[::-1]+points[::3],dict(meta,filename="unknown",order="none"))
        self.assertGreater(len(a),50)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(cKDTree(np.asarray(points,float)).query(a)[0].max(),.15)

    def test_reversal_preserves_edge_projection(self):
        z=np.array([0j,2+1j,2j,3+0j])
        y=np.array([1+.5j,.4+1.73j,1+.2j,3.2+0j,-.2+.01j])
        def project(q):
            i,u,d=sensor._project(q,y)
            self.assertTrue(np.all((0<=u)&(u<=1)))
            np.testing.assert_allclose(q[i]+(q[i+1]-q[i])*u,y+d,atol=1.e-12)
            return abs(d)
        np.testing.assert_allclose(project(z),project(z[::-1]),atol=1.e-12)

    def test_scale_and_short_input(self):
        p,m=mask(1)
        s=sensor.guide(p,m)
        q=sensor.guide([(x*2,y*2) for x,y in p],{"mm_per_pixel":"1/10"})
        np.testing.assert_allclose(s*2,q,rtol=0,atol=1.e-11)
        self.assertEqual(sensor.refine(p,m,{}),{})
        np.testing.assert_allclose(sensor.guide(p[:6],m),np.asarray(p[:6],float))
        with self.assertRaises(ValueError):
            sensor.guide(p,{"mm_per_pixel":"0"})

    def test_polish_and_replay(self):
        for k in (1,2,3):
            with self.subTest(count=k):
                points,meta=mask(k)
                y=np.asarray(points,float)
                x=source(k)
                x[:3]*=1.005
                a=free.evaluate(x,complex(.19,-.13),y,cKDTree(y))
                candidates={str(k):a}
                original=deepcopy(candidates)
                improved=sensor.refine(points,meta,candidates)
                self.assertEqual(candidates,original)
                self.assertEqual(set(improved),{str(k)})
                row=improved[str(k)]
                self.assertGreater(a["score"],.15)
                self.assertLess(row["score"],.15)
                np.testing.assert_array_equal(np.array(row["x"][3:6])>0,x[3:6]>0)
                got=free.certify(points,Q(3,20),improved)
                self.assertEqual(got["upper_count"],k)
                self.assertTrue(free.inverse.verify(points,Q(3,20),got))


if __name__=="__main__":
    unittest.main()
