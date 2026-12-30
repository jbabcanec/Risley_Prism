"""Test the independent annular order and rotational obstructions."""
from copy import deepcopy
from random import Random
import unittest

from . import lower, radial


class RadialTests(unittest.TestCase):
    def test_both_tail_sweeps(self):
        rng = Random(602)
        for seed in range(40):
            p = [(rng.randint(-9,9),rng.randint(-9,9)) for _ in range(48)]
            pts,R,_ = lower._data(p,seed%4,2)
            radii = [u[0] for u in pts]
            graph = radial._edges(pts,R)
            for rising in (False,True):
                for _,i,j,count in radial._tails(graph,radii,R,rising):
                    self.assertEqual(count,radial._components(graph,radii,R,i,j))

    def test_symmetric_angular_gap(self):
        p = [(x,s*x) for x in range(17) for s in (1,-1)]
        self.assertIsNone(lower.exclude(p,".8",2))
        cert = radial.exclude(p,".8")
        self.assertEqual(cert["components"],2)
        self.assertEqual(cert["small"],[])
        self.assertTrue(radial.verify(p[::-1],".8",cert))
        self.assertFalse(radial.verify(p,".81",cert))
        self.assertFalse(radial.verify(p+[(100,100)],".8",cert))

    def test_small_power_and_tamper(self):
        p = [(x,4*s*x) for x in range(17) for s in (1,-1)]
        cert = radial.exclude(p,"2.1")
        self.assertEqual(cert["small"][0][0],2)
        self.assertTrue(radial.verify(p,"2.1",cert))
        for key,value in (("small",[]),("band",[0,0]),("components",1),
                          ("large",[2,1,[1,0,0]]),("order_floor",3)):
            bad = deepcopy(cert)
            bad[key] = value
            self.assertFalse(radial.verify(p,"2.1",bad))

    def test_constant_and_rotation(self):
        self.assertIsNone(radial.exclude([(0,0)],0))
        self.assertIsNone(radial.exclude([(2,1),(2,1)],0))
        self.assertIsNone(radial.exclude([(1,-1),(1,1),(-1,1),(-1,-1)],1))
        # Four symmetric spokes. A gap alone cannot exclude fourth order.
        p = [(i*x,i*y) for x,y in ((1,0),(-1,0),(0,1),(0,-1)) for i in range(20)]
        self.assertIsNone(radial.exclude(p,".51"))

    def test_closed_disk_contact(self):
        p = [(0,0),(3,4),(6,8)]
        pts,R,_ = lower._data(p,"2.5",2)
        self.assertEqual(radial._edges(pts,R),[[1],[0,2],[1]])
        self.assertEqual(radial._window([0,25,100],5,1,1),(0,3))


if __name__=="__main__":
    unittest.main()
