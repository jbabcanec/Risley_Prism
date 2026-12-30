import copy
import gzip
import json
import unittest
from fractions import Fraction as F
import numpy as np
import certify as ck
import resolve as r
from program import plan_points

class Pair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.item=json.loads(gzip.decompress(ck.ARCHIVE.read_bytes()))['D4']
        cls.cmd=json.loads(gzip.decompress((ck.HERE/'controls'/'D4.json.gz').read_bytes()))

    def test_lower_and_upper(self):
        row=ck.audit('D4',self.item,self.cmd)
        self.assertEqual(row['minimum'],2)
        self.assertLess(float(row['total_pct_upper']),5.)
        z=copy.deepcopy(self.cmd)
        z['offsets']=[0]*z['N']
        with self.assertRaises(ArithmeticError):
            ck.audit('D4',self.item,z)

    def test_seam_and_rate(self):
        for bad in [[0,1,2,2],[0,0,-2,-1],[0,0,True,1],[1,1,1,1]]:
            drive=dict(self.cmd,N=4,offsets=bad)
            with self.assertRaises(ArithmeticError):ck.enclose(drive)

    def test_time_law(self):
        n=self.cmd['N']
        T=len(self.cmd['offsets'])//n
        for w in (1/64,.5):
            t=np.arange(25000)/n/19
            theta=r.motor_turns(self.cmd,t,w)
            self.assertLessEqual(np.max(np.abs(np.diff(theta,axis=0)*n*19-1)),.20000001)
            self.assertTrue(np.allclose(r.motor_turns(self.cmd,t+T,w)-theta,T,atol=1e-12))

    def test_non_field(self):
        # A generated star with four arms. No extraction-specific data.
        P=[(i/100,0) for i in range(-75,76)]+[(0,i/100) for i in range(-75,76)]
        out=r.decide(P,'.11')
        self.assertEqual((out['status'],out['lower'],out['upper']),('MINIMUM',2,2))
        self.assertTrue(r.verify(P,'.11',out))
        bad=copy.deepcopy(out)
        bad['lower']=1
        self.assertFalse(r.verify(P,'.11',bad))
        self.assertFalse(r.verify(P+[(3,2)],'.11',out))
        self.assertEqual(r.decide(P,'.11',ticks=(),triple_limit=0)['status'],'UNRESOLVED')

    def test_stationary(self):
        p=[(0,0),(0,.01)]
        out=r.decide(p,'.2')
        self.assertEqual((out['status'],out['lower'],out['upper']),('MINIMUM',1,1))
        self.assertTrue(r.verify(p,'.2',out))

    def test_impossible(self):
        out=r.decide([(0,0),(1,0)],'.49')
        self.assertEqual(out['status'],'NO')
        self.assertEqual(out['reason'],'disconnected')
        self.assertTrue(r.verify([(1,0),(0,0)],'.49',out))

if __name__=='__main__':unittest.main()
