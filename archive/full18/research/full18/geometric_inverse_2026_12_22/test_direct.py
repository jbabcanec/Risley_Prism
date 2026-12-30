"""Regression checks for the clock-free constructors and implicit problems."""
from fractions import Fraction as Q
from pathlib import Path
from itertools import combinations
import subprocess
import unittest

from . import algebraic,common,free,landmarks,rank_two,registration
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
Z3=ROOT/".codex-deps"/"z3_exact"/"bin"/"z3.exe"


class Direct(unittest.TestCase):
    def test_angle_bounds(self):
        for pair,num in zip(combinations(range(3),2),(392,353,428)):
            self.assertGreater(rank_two.determinant(pair)[0],Q(num,1000))
        self.assertTrue(rank_two.check())

    def test_symbolic_caps(self):
        for d in (1,4,23):
            self.assertEqual([algebraic.plan(k,d)["bound"] for k in (1,2,3)],
                             [1,640*d,(1536*d)**2])
        for p in ([],[(1,2,1),(1,2,-1)],[(0,0,1)],[(-1,3,5)]):
            self.assertRaises(ValueError,algebraic.compile_smt,p)

    @unittest.skipUnless(Z3.exists(),"local SMT parser missing")
    def test_smt_syntax(self):
        for k,opt in ((1,False),(2,False),(3,False),(3,True)):
            formula=algebraic.compile_smt([(2,0,1),(0,2,1),(0,0,-1)],
                                        [[(1,0,1)]],k,exception=opt)
            self.assertIn("planeTest" if opt else "window",formula)
            # Parse/type-check. Deliberately do not run free-hardware elimination.
            p=subprocess.run([str(Z3),"-in","-smt2"],capture_output=True,text=True,
                input=formula.replace("(check-sat)","(get-info :version)"),timeout=20)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            self.assertIn(":version",p.stdout)

    def test_endpoint_elimination(self):
        for k in (2,3):
            f=np.array([-1.17,.63,2.31])[:k]
            c=np.array([1.3+.31j,-.54-.73j,.25-.4j])[:k]
            cut=.38
            def at(u):
                a=c*np.exp(1j*landmarks.TAU*f*u)
                v=1j*(a@f)
                return -11+2j+a.sum(),v/abs(v)
            a,t=at(0)
            b,w=at(1)
            p,_=at(cut)
            co,ok=landmarks.linear(f[None,:],(a,b,t,w,p),np.array([cut]))
            self.assertTrue(ok[0])
            np.testing.assert_allclose(co[0],c,rtol=0,atol=1.e-12)
            co,ok=landmarks.linear(f[None,:],(a,b,-t,w,p),np.array([cut]))
            self.assertFalse(ok[0])
            np.testing.assert_allclose(co[0],c,rtol=0,atol=1.e-12)

    def test_no_closing_edge(self):
        _,_,dis=free._nearest(np.array([0j,2j,2+2j,2+0j]),np.array([1+0j]))
        self.assertAlmostEqual(abs(dis[0]),1)

    def test_support_translation(self):
        z=np.array([1+4j,2+1j,-.1j,.8+2j])
        rot=np.exp(2j*np.pi*5/48)
        c,r=registration.canonical(np.vstack((z,4*rot*z+2-6j)))
        self.assertAlmostEqual(abs(c[1]-4*rot*c[0]-2+6j),0,places=10)
        self.assertAlmostEqual(r[1],4*r[0])

    def test_time_origin_invariance(self):
        n=np.array([[1,3],[2,-1],[3,1]])
        phi=np.array([-.374,.213])
        amplitudes=np.array([1.5,.72])
        shifts=np.array([.514,.317,-.02])
        co=amplitudes*np.exp(1j*landmarks.TAU*(phi+n*shifts[:,None]))
        p=common.home(n,co,96)
        m=np.c_[n[:,1],-n[:,0]]
        delta=m@(p-phi)
        np.testing.assert_allclose(delta,np.rint(delta),atol=1.e-12)

    def test_permutation(self):
        p=landmarks.xy(1.27*np.exp(1j*np.arange(144)*.017))+[-3,4]
        self.assertEqual(free.recover(p,.1,counts=(1,)),
                         free.recover(np.vstack([p[::-1],p[11:37]]),.1,counts=(1,)))


if __name__=="__main__":
    unittest.main()
