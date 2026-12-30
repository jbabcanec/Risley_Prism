"""Proof checks for assigned-time four-variable elimination."""
import json
from fractions import Fraction as Q
from math import inf
import unittest

from . import Problem, fiber_cover as fc
from .bounds import arithmetic, domain, Rays
from .cover import _bands
from .proof import witness


class FiberTests(unittest.TestCase):
    def test_disk_and_clock_bounds(self):
        self.assertTrue(fc.check_disks())
        ctx = arithmetic(80)
        self.assertEqual(fc._RADIUS,Q("183.79213"))
        self.assertLess(fc._turn_bound(Q(1,20),ctx),210)
        self.assertIsNone(fc._turn_bound(Q(1,7),ctx))

    def test_root_rejections_and_replay(self):
        for pts,times,why in (
            ([(209,0)], [0], "disk"),
            ([(197,0),(-197,0)], [0,1], "disk"),
            ([(185,0),(-95,163),(-95,-163)], [0,1,2], "disk"),
            ([(120,0),(-120,0)], ["1/20",0], "turn"),
        ):
            p = Problem(pts,".01",times=times)
            status,cert,stats = fc.search(p,1,inf)
            self.assertEqual(status,"NO")
            self.assertEqual(stats["methods"][why],1)
            self.assertTrue(fc.verify(p,json.loads(json.dumps(cert))))
            bad = dict(cert,visited=True)
            self.assertFalse(fc.verify(p,bad))
            bad = dict(cert,depth=1)
            self.assertFalse(fc.verify(p,bad))
            self.assertFalse(fc.verify(Problem(pts,"10",times=times),cert))

    def test_dual_pivots_and_degeneracy(self):
        # A weighted sum of the first four inequalities contradicts the
        # last. Feasibility is restored at equality, down to one integer.
        scale = 10**80
        rows = [(-3*scale,0,0,0,-5*scale),(1,-2,0,0,0),
                (1,1,-3,0,0),(1,1,1,-4,0)]
        # x>=5/3, y>=5/6, z>=5/6, d>=5/6. Total >=25/6.
        for sign in (-1,0,1):
            test = rows+[(6*scale,)*4+(25*scale+sign,)]
            for i in range(len(test)):
                self.assertEqual(fc._possible(test[i:]+test[:i]),sign>=0)
        self.assertFalse(fc._possible([(1,0,0,0,4),(-1,0,0,0,-5)]))
        self.assertTrue(fc._possible([(0,0,0,0,0)]))
        self.assertFalse(fc._possible([(0,0,0,0,-1)]))

    def test_shared_geometry_rules_out_two_individually_possible_rows(self):
        ctx = arithmetic(96)
        # The same centered parallel slabs at either time require the
        # same source offset, even though each reading separately fits.
        fixed = [Q(0)]*9+[Q("1.5")]*3+[100,5,0,0,0,0]
        box = list(domain("december",ctx))
        for j in fc._AXES:
            box[j] = fixed[j],fixed[j]
        rays = Rays(box,"december",ctx)
        p = Problem([(-2,0),(2,0)],".01",times=[0,"1/20"])
        bands = _bands(p,ctx,False)
        for t,b in zip(p.times,bands):
            self.assertTrue(fc._fiber(rays,[t],[b],inf))
        self.assertFalse(fc._fiber(rays,p.times,bands,inf))
        # The local contradiction cannot reject different directions.
        self.assertEqual(fc.search(p,3,inf)[0],"UNKNOWN")

    def test_affine_against_direct_exact_replay(self):
        ctx = arithmetic(100)
        x = list(map(Q,("1.12","-.45","2.09",".125",".098",".061",
                        ".02","-.035",".044","1.47","1.51","1.40",
                        "117","7",".014","-.011","1","-.3")))
        box = list(domain("december",ctx))
        for j in fc._AXES:
            box[j] = x[j],x[j]
        broad = Rays(box,"december",ctx)
        times = tuple(Q(i,20) for i in range(13))
        data = [fc.affine(broad,t) for t in times]
        for geometry in ((1,Q("-.3"),7,117),(-5,5,15,20),(5,-5,10,200)):
            x[16],x[17],x[13],x[12] = geometry
            ray = Rays([(v,v) for v in x],"december",ctx)
            coeff = tuple(ctx.iv(v) for v in (1,*geometry))
            points = []
            for t,(xy,guards) in zip(times,data):
                values = [sum(i*j for i,j in zip(f,coeff)) for f in (*xy,*guards)]
                direct = ray.trace(ray.orientations(t,t),strict=True)
                for a,b in zip(values,direct):
                    self.assertLessEqual(max(a.l,b.l),min(a.h,b.h))
                self.assertTrue(all(a.l>0 for a in values[2:]))
                points.append(tuple(Q(a.l+a.h,2*ctx.S) for a in direct))
            p = Problem(points,"1/1000000000",times=times)
            self.assertTrue(witness(p,x,times))
            self.assertTrue(fc._fiber(broad,times,_bands(p,ctx,False),inf))
            self.assertEqual(fc.search(p,5,inf)[0],"UNKNOWN")

    def test_limits_and_modes(self):
        p = Problem([(120,0),(-120,0)],".01",mode="grid",deadline=".05")
        self.assertEqual(fc.search(p,0,inf)[0],"UNKNOWN")
        self.assertEqual(fc.search(p,10,0)[0],"UNKNOWN")
        self.assertEqual(fc.search(p,1,inf)[0],"NO")
        for q in (Problem([(0,0)],0),Problem([(0,0)],0,times=[0],prior="october"),
                  Problem([(0,0)],0,mode="grid",ordered=False)):
            with self.assertRaises(ValueError):
                fc.search(q,10,inf)


if __name__=="__main__":
    unittest.main()
