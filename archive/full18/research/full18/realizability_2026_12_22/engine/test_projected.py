"""Structural checks of conditional fitting. A proposal is never a proof."""
from fractions import Fraction as Q
from time import perf_counter
import unittest

try:
    import numpy as np
    import scipy
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("projected proposals need NumPy and SciPy") from exc

from . import fit, projected as vp
from .problem import Problem
from .proof import witness


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([1.12,-.45,2.09,.125,.098,.061,.02,-.035,.044,
                           1.47,1.51,1.40,117.,7.,.014,-.011,1.,-.3])
        self.t = np.arange(200)/20
        self.y = fit.forward(self.x,self.t)

    def test_affine_identity_and_guards(self):
        a,h = vp._affine(self.x,self.t)
        self.assertEqual(a.shape,(400,5))
        self.assertEqual(h.shape,(1200,5))
        for g in ([117,7,1,-.3],[200,15,-4.,4.5],[20,.5,5,0]):
            x = self.x.copy()
            x[vp._G] = g
            out,valid,j,_,_ = fit._rays(x,self.t,True)
            v = np.r_[1.,g]
            np.testing.assert_allclose(a@v,out.ravel(),rtol=0,atol=3e-12)
            np.testing.assert_allclose(a[:,1:],j.reshape(-1,18)[:,vp._G],
                                       rtol=0,atol=3e-13)
            np.testing.assert_array_equal(((h@v).reshape(6,-1)>0).all(axis=0),valid)
        self.assertFalse(valid.all())

    def test_elimination_and_projected_tangent(self):
        wrong = self.x.copy()
        wrong[vp._G] = [80.,3.,4.,2.]
        z,r = vp._project(wrong,self.t,self.y)
        np.testing.assert_allclose(z,self.x,rtol=0,atol=2e-11)
        B = vp._linearize(z,self.t,r)
        a,_ = vp._affine(z,self.t)
        self.assertEqual(B.shape,(400,14))
        np.testing.assert_allclose(a[:,1:].T@B,0,atol=1e-9)
        # At zero residual the projected Jacobian is the differential of
        # the eliminated residual, including the index-to-kick change.
        for d,b in zip(np.eye(14)*1e-7,B.T):
            _,plus = vp._project(vp._move(z,d),self.t,self.y)
            _,minus = vp._project(vp._move(z,-d),self.t,self.y)
            np.testing.assert_allclose((plus-minus)/2e-7,b,rtol=3e-6,atol=3e-6)

    def test_rank_deficiency_and_guard_repair_by_lp(self):
        # With all indices one, both lengths are invisible at normal
        # incidence. A too-small gap still makes the ray nonphysical.
        x = np.array([1.,0.,0.,.2,0.,0.,0.,0.,0.,1.,1.,1.,
                      100.,.5,0.,0.,5.,0.])
        t = np.arange(4)/20
        y = np.tile([5.,0.],(4,1))
        z,r = vp._project(x,t,y)
        self.assertGreater(abs(r).max(),1.)
        w = vp._minimax(z,t,y,.01,perf_counter()+5)
        self.assertIsNotNone(w)
        self.assertGreater(w[13],1.)
        p = Problem(y,".01",times=t)
        self.assertIsNotNone(witness(p,w,p.slots,96))

    def test_assigned_grid_and_noisy_record(self):
        noise = np.random.default_rng(42).uniform(-.0099,.0099,size=self.y.shape)
        for points in (self.y,self.y+noise):
            p = Problem(points,".01",mode="grid",deadline="9.95")
            _,z,t = next(vp.proposals(p,perf_counter()+5))
            self.assertEqual(t,p.slots)
            self.assertIsNotNone(witness(p,z,t,96))

    def test_zero_tolerance_near_start(self):
        # Zero error requires a separate existence proof. This check is
        # only for the starting point consumed by the interval algorithm.
        p = Problem(self.y[:9],0,times=[Q(i,20) for i in range(9)])
        _,x,t = next(vp.proposals(p,perf_counter()+5))
        self.assertLess(np.max(abs(fit.forward(x,t)-self.y[:9])),1e-8)
        self.assertIsNone(witness(p,x,t,96))

    def test_split_line_and_replay(self):
        rates = np.array([1.,-1.,2.])
        amp = np.array([2.+1j,-3j,1.+2j])
        self.assertFalse(list(vp._split_lines(rates,0.,amp)))
        amp[2] = .01
        seeds = list(vp._split_lines(rates,0.,amp))
        self.assertEqual({v[0] for v in seeds},{1.,-1.})
        for v in seeds:
            self.assertEqual(v[0],v[1])
            lever = v[12]+(v[13]+3/v[9])*np.array([2.,1.,0.])
            parts = v[3:6]*(v[9:12]-1)*lever*np.exp(2j*np.pi*v[6:9])
            np.testing.assert_allclose(parts[:2].sum(),amp[rates==v[0]][0],atol=1e-11)
        for split in (0.,.0001):
            x = self.x.copy()
            x[1] = x[0]+split
            p = Problem(fit.forward(x,self.t),".01",times=self.t)
            _,z,t = next(vp.proposals(p,perf_counter()+5))
            self.assertIsNotNone(witness(p,z,t,96))

    def test_scope_deadline_and_time_conflict(self):
        stop = perf_counter()+5
        p = Problem(self.y,".01",times=self.t)
        self.assertIsNone(next(vp.proposals(p,perf_counter()-1),None))
        for q in (Problem(self.y,".01"), Problem(self.y,".01",mode="grid",ordered=False),
                  Problem(self.y,".01",times=self.t,prior="october"),
                  Problem([[0,0],[1,1]],".01",times=[0,0])):
            self.assertIsNone(next(vp.proposals(q,stop),None))


if __name__=="__main__":
    unittest.main()
