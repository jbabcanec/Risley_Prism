"""Algebra, unlabeled traversal and proof integrity of the optional fast path."""
from copy import deepcopy
from fractions import Fraction as Q
import unittest

try:
    from . import propose as search
    import numpy as np
except ImportError:
    search=None

from .test_verify import ARC,COUPLED


@unittest.skipIf(search is None,"numeric proposal search needs NumPy and SciPy")
class Proposals(unittest.TestCase):
    def test_schur_step(self):
        rng=np.random.default_rng(2307)
        n,m=175,20
        def noise(shape):
            return rng.normal(size=shape)+1j*rng.normal(size=shape)
        d,J,v=noise(n),noise((n,m)),noise(n)
        step,dt=search._linear(d,J,v,.18,6)
        h=np.r_[1j*v,v]/np.tile(abs(v),2)
        w=np.repeat([1.,.18],n)
        w[[0,n-1,n,2*n-1]]=np.sqrt(n/30)
        A=(np.vstack((J,J))*h.conj()[:,None]).real*w[:,None]
        b=(np.r_[d,d]*h.conj()).real*w
        reg=.012*(np.sqrt(np.sum(A*A,axis=0))+1.e-10)
        expected=np.linalg.lstsq(np.vstack([A,np.diag(reg)]),np.r_[b,np.zeros(m)],rcond=None)[0]
        np.testing.assert_allclose(step,expected,rtol=1.e-10,atol=1.e-11)
        self.assertEqual((dt[0],dt[-1]),(0.,0.))

    def test_crossing(self):
        t=np.linspace(.09,5.81,800)
        points=np.column_stack((np.sin(t),np.sin(2*t)))
        path=search._thread(np.unique(points,axis=0))
        order=search.cKDTree(points).query(search._xy(path))[1]
        self.assertEqual(len(path),len(t))
        self.assertTrue(np.all(np.diff(order)==1) or np.all(np.diff(order)==-1))

    def test_monotone_projection(self):
        rng=np.random.default_rng(35)
        for n in range(3,100):
            t=np.linspace(0,1,n)
            h=rng.normal(size=n)
            h[[0,-1]]=0
            s=search._step(t,h)
            self.assertEqual((s[0],s[-1]),(0.,1.))
            self.assertTrue(np.all(np.diff(s)>=0))

    def test_unknown_order_and_shift(self):
        p=search.snell.forward(ARC,np.linspace(0,4.5,200))
        a=search.recover(p,.08)
        self.assertEqual(a["count"],1)
        self.assertTrue(search.check(p,.08,a))
        dup=np.vstack((p[::-1],p[::4]))
        self.assertEqual(a,search.recover(dup,.08))
        b=[[Q(str(x))+10**35,Q(str(y))-9] for x,y in dup]
        moved=search.recover(b,.08)
        self.assertEqual(moved["proof"],a["proof"])
        self.assertTrue(search.check(b,.08,moved))
        for key,val in (("translation_mm",["1","3"]),("settings",[]),("count",2),("upper_mm",0)):
            bad=deepcopy(moved)
            bad[key]=val
            self.assertFalse(search.check(b,.08,bad))

    def test_open_trajectory(self):
        p=search.snell.forward(COUPLED,np.linspace(0,4.5,1100))
        np.random.default_rng(74).shuffle(p)
        d=search.recover(p,.08,cap=3)
        self.assertTrue(search.check(p,.08,d))
        self.assertTrue(any(Q(s).denominator>1 for s in d["proof"]["turns"]))
        self.assertFalse(search.check(np.vstack([p,[300,60]]),.08,d))

    def test_limits(self):
        self.assertEqual(search.recover([[0,0]],1),dict(status="UNKNOWN"))
        for p,eps in [([],0),([[3,2]],-.1),([[0,1,2]],1)]:
            with self.assertRaises(ValueError):
                search.recover(p,eps)
