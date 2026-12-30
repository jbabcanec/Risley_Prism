"""Geometric, optical and adversarial tests for the programmable controller."""
import copy
import json
import random
import unittest
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
from planner import squared, tour, schedule
from drive import compile_drive, verify, angles, DEN
from certificate import check
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from research.full18.realizability_2026_12_22.engine.fit import _rays
from research.full18.window_inverse_2026_12_22.test_extent_family import chart
from research.full18.window_inverse_2026_12_22 import inverse
from research.full18.window_inverse_2026_12_22.test_verify import sample
from research.full18.robust_replication_2026_12_23.constant import count

class Geometry(unittest.TestCase):
    def test_exact_threshold(self):
        self.assertIsNone(tour([(0,0),(3,4)],F('2.499999999')))
        self.assertEqual(tour([(0,0),(3,4)],F('2.5')),[(0,0),(3,4),(0,0)])
        self.assertEqual(tour([(0,1),(0,1)],0),[(0,1)])
        self.assertIsNone(tour([(0,0),(0,'1e-10')],0))
        with self.assertRaises(ValueError):
            schedule([(0,0),(0,'8.001')],5,1)

    def test_random_rational_graphs(self):
        rng=random.Random(1013)
        for _ in range(250):
            p=set((F(rng.randrange(-32,33),5),F(rng.randrange(-40,41),7))
                  for _ in range(rng.randint(1,40)))
            e=F(rng.randint(0,20),10)
            walk=tour(list(p),e)
            todo=[next(iter(p))]
            left=p-set(todo)
            while todo:
                a=todo.pop()
                reach={b for b in left if squared(a,b)<=4*e*e}
                todo.extend(reach)
                left-=reach
            self.assertEqual(not left,bool(walk))
            if walk:
                self.assertEqual(set(walk),p)
                self.assertEqual(walk[0],walk[-1])
                self.assertTrue(all(squared(a,b)<=4*e*e for a,b in zip(walk,walk[1:])))

    def test_disconnected_and_work_limits(self):
        with self.assertRaises(ValueError):
            compile_drive([(0,0),(0,1)],'.49','.01')
        with self.assertRaises(ValueError):
            compile_drive([(0,0)],0,'.01',limit=5)

class Optics(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(check()['boxes'],1024)

    def test_round_trip(self):
        for p,e in [([(0,0)],0), ([(0,8)],0),([(-8,0),(8,0)],8),
                    ([(0,0),(0,-1),(1,0),(0,1),(-1,0)],'.5')]:
            r=F('0.025')
            cmd=compile_drive(p,e,r)
            info=verify(p,e,r,json.loads(json.dumps(cmd)))
            t=np.linspace(0,info['turns'],100001)
            y=angles(cmd,t)/(2*np.pi)
            self.assertLessEqual(np.max(np.abs(np.diff(y,axis=0)/(t[1]-t[0])-1)),.2)
            self.assertTrue(np.allclose(y[-1]-y[0],info['turns']))
            x=[0]*3+[.32]*3+list(y.T)+[1.55]*3+[200,4]+[0]*4
            pts,ok,*_=_rays(x,0*t,False)
            self.assertTrue(ok.all())
            d=np.linalg.norm(pts[:,None]-np.asarray(p,dtype=float)[None,:],axis=-1)
            self.assertLessEqual(max(d.min(0).max(),d.min(1).max()),float(F(info['total_upper_mm'])))

    def test_forged_command(self):
        p=[(0,0),('.1','0')]
        cmd=compile_drive(p,'.05','.01')
        for pair in [[DEN,0],[True,0],[0,0],[DEN//10,-DEN//10]]:
            bad=copy.deepcopy(cmd)
            # Aim at the nonzero vertex. The padded hold at the origin
            # legitimately accepts z=0 within the residual budget.
            _,steps,_=schedule(p,'.05','.01')
            bad['z'][steps[0][2]]=pair
            with self.assertRaises(AssertionError):
                verify(p,'.05','.01',bad)
        with self.assertRaises(AssertionError):
            verify([(0,1),('.1',1)],'.05','.01',cmd)

    def test_minimum_count_for_each_ceiling(self):
        # The independent reach test excludes every smaller count on these
        # synthetic examples. Supply only feasible designs to the count API.
        for k in [1,2,3]:
            x=chart(k)
            x[:3]=map(F,[".98","1.01","1.02"])
            x[14:]=map(F,[".001","-.002",".2","-.3"])
            T=F(4,5)
            p,t,h=inverse._setup(sample(x,T,600),F(1))
            z=inverse.window.certify(p,t,x,T)
            w=dict(kind="continuous_v1",count=k,status="FEASIBLE",settings=list(map(str,x)),
                   duration_s=str(T),translation_mm=["0","0"],proof=z,upper_mm=z["upper_mm"])
            seed=inverse._result(h,1,None,w)
            result=count.decide(p,t,'.001',exact=True,budget=0,seed=seed)
            self.assertTrue(count.verify(p,t,'.001',result))
            self.assertEqual((result['status'],result['guaranteed_count']),('MINIMUM',k))

if __name__=='__main__':
    unittest.main()
