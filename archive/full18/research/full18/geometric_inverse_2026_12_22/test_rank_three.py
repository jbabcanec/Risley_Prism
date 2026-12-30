"""Exact enclosures and an independent numerical check of the normalization."""
import unittest
from fractions import Fraction as Q
from . import rank_three


class ThreePhaseRank(unittest.TestCase):
    def test_uniform(self):
        self.assertTrue(rank_three.check())
        for b in (72,96,144):
            lo,hi=rank_three.determinant(b)
            self.assertGreater(lo,Q(219,1000))
            self.assertLess(hi,Q(21,5))

    def test_branch_jacobian(self):
        import numpy as np
        from research.full18.realizability_2026_12_22.engine.fit import jacobian
        cols=rank_three.columns()
        rng=np.random.default_rng(238917)
        for _ in range(36):
            x=np.r_[.7,-.3,.1,rng.uniform(.0001,.32,3), .5,0,.25,
                    rng.uniform(1.01,1.55,3), rng.uniform(20,200),
                    rng.uniform(10,15),rng.uniform(-.034,.034,2), rng.uniform(-1,1,2)]
            result=jacobian(x,np.array([0.]))[0,:,7:9]
            self.assertTrue(np.isfinite(result).all())
            q=x[14:16]/np.sqrt(1+x[14:16]@x[14:16])
            for j,e in enumerate(np.array([[-1,0],[1,0],[0,1]],float)):
                n,r=x[9+j],x[3+j]
                I=np.sqrt(n*n-q@q)-r*(e@q)
                b=r*(n*n-1)/(I+np.sqrt(I*I-(1+r*r)*(n*n-1)))
                q=q+b*e
                if j:
                    norm=result[:,j-1]/(2*np.pi*b*x[12])
                    for val,bound in zip(norm,cols[j-1]):
                        self.assertLessEqual(bound.l/2**bound.b,val)
                        self.assertLessEqual(val,bound.h/2**bound.b)
            self.assertGreater(np.linalg.det(result),0)
