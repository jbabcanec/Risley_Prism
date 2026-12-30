"""Structural regressions for the fixed-optics geometry reductions."""

from fractions import Fraction as Q
import unittest
from unittest.mock import patch

import geometry_witness as g
import clock_chart as clock
import range_bound
from stock import RADIUS, stock_result, verify
from timed_trace import trace_rays


def axial():
    op = {name:Q(0) for name in g.OPTICS}
    op.update({f"n{j}":Q(3,2) for j in (1,2,3)})
    return op


class GeometryTests(unittest.TestCase):
    def test_clock_chart_native_tick_branch_and_row_powers(self):
        from optical_graph import Expr
        p_var,z_var = (Expr({((k,1),):Q(1)}) for k in ("p","z"))
        u,vv,den = clock.rotation_fraction(p_var,z_var,-4)
        vals = {"p":Q(2,5),"z":Q(-2,19)}
        a,b,c = [g.algebra._evaluate(f,vals,{}) for f in (u,vv,den)]
        self.assertEqual((a/c,b/c),clock.rotation_at(vals["p"],vals["z"],-4))
        self.assertEqual(max(sum(d for _,d in mon) for mon in den),10)
        p,v = Q(3,4),Q(-1,4)
        times = [Q(-1,60),Q(1,20),0,Q(1,60)]
        grid = clock.clock_description(times)
        self.assertEqual((grid.D,grid.m,grid.K,grid.indices),(60,3,60,(-1,3,0,1)))
        z = clock.tick_from_native(v,grid.m)
        self.assertEqual(clock.native_speed(z,grid.m),v)
        self.assertTrue(clock.speed_admits(z,grid.m,-v))
        self.assertFalse(clock.speed_admits(z,grid.m,-v-Q(1,10000)))
        self.assertFalse(clock.speed_admits(Q(1,3)+Q(1,99),3,1))
        op = axial() | {"r1":Q(1,20),"p1":p,"v1":v}
        # The old one-row lift takes a Chebyshev principal root. The new
        # inverse isolates a root of the imaginary-minus-real speed equation.
        for h,t in zip(grid.indices,times):
            self.assertEqual(clock.rotation_at(p,z,h),next(g._exact_orient(op,Q(t))))
        for h in (-104,0,250):
            self.assertEqual(clock.rotation_at(p,clock.tick_from_native(0,3),h),
                             ((1-p*p)/(1+p*p),2*p/(1+p*p)))
        self.assertEqual(clock.clock_description([]).D,20)
        with self.assertRaises(ValueError):
            clock.tick_from_native(0,0)

    def test_clock_epoch_translation_and_signed_wedge_gauge(self):
        r,p,v = Q(3,20),Q(1),Q(1,10)
        anchor = Q(1,20)
        times = [-anchor,anchor,3*anchor]
        moved,pa = clock.rephase(r,p,v,0,anchor)
        self.assertEqual(moved,-r)
        self.assertTrue(-1 <= pa <= 1)
        original, shifted = clock.clock_description(times),clock.clock_description(times,anchor=anchor)
        for h,k in zip(original.indices,shifted.indices):
            self.assertEqual(tuple(r*c for c in clock.rotation_at(p,v,h)),
                             tuple(moved*c for c in clock.rotation_at(pa,v,k)))
        epoch = Q(10**10,1009)
        relative = clock.clock_description([epoch,epoch+Q(1,20)],anchor=epoch)
        absolute = clock.clock_description([epoch,epoch+Q(1,20)])
        self.assertEqual(relative.K,20)
        self.assertGreater(absolute.K,10**10)
        self.assertEqual(clock.rephase(0,0,0,epoch,0),(Q(0),Q(0)))

    def test_strict_stock_uneven_clock_full_turn_and_original_rows(self):
        chart = range_bound.stock_domain((1,2),signs=(1,-1)).chart_at()
        chart.update(v1=Q(1,1200),v2=Q(-1,1200),p1=Q(7,8),p2=Q(-4,5),
                     tx=Q(1,60),ty=Q(-1,100),g=Q(9),d=Q(137),bx=Q(3,4),by=Q(-3,2))
        times = [Q(-19,23),Q(5,41),Q(13,91),Q(27),Q(27),Q(23,19)]
        hits = trace_rays(times,chart,96)[0]
        pairs = [tuple(round((v.lower+v.upper)*5000)/Q(10000) for v in pos) for pos in hits]
        pairs[4] = (pairs[4][0]+Q(1,700),pairs[4][1]-Q(1,600))
        eps = Q(1,100)
        self.assertTrue(g.outer_geometry_possible(times,pairs,eps,chart))
        for solve, kwargs in [(g.propose_geometry,{}),(g.inner_geometry,{"reserve":Q(1,2000)})]:
            with self.subTest(solver=solve.__name__):
                candidate = solve(times,pairs,eps,chart,aperture_radius=RADIUS,**kwargs)
                self.assertIsNotNone(candidate)
                self.assertEqual(Q(candidate["p1"]),chart["p1"])
                proof = stock_result(times,pairs,eps,candidate,"pair",exact_contact=False)
                self.assertIsNotNone(proof)
                self.assertTrue(verify(times,pairs,eps,"pair",proof))

    def test_only_algebraic_geometry_fits_closed_touch(self):
        op = axial() | {"r3":Q(1,16)}
        times, pairs = [0,0], [(3,0),(5,0)]
        box = {"bx":(0,0),"by":(0,0),"g":(8,8),"d":(50,200)}
        options = {"geometry_bounds":box,"aperture_radius":10}
        proposal = g.propose_geometry(times,pairs,1,op,**options)
        if proposal is not None:
            self.assertEqual(g.algebra.certify_chart(times,pairs,1,proposal)["status"],"PENDING")
        self.assertIsNone(g.inner_geometry(times,pairs,1,op,**options))
        self.assertTrue(g.outer_geometry_possible(times,pairs,1,op,geometry_bounds=box))
        solution = g.exact_geometry(times,pairs,1,op,**options)
        d = g.algebra._decode(solution["d"])
        self.assertTrue(5*d*d-512*d-16240 == 0 and d>0)
        self.assertEqual(g.algebra.certify_chart(times,pairs,1,solution)["status"],"YES")

    def test_aperture_circle_contact_and_tilted_face_metric(self):
        op = axial()
        times, pairs = [0],[(3,4)]
        self.assertIsNotNone(g.exact_geometry(times,pairs,0,op,aperture_radius=5))
        self.assertIsNone(g.exact_geometry(times,pairs,0,op,aperture_radius=5-Q(1,10**15)))
        self.assertIsNotNone(g.inner_geometry(times,pairs,0,op,aperture_radius=6))
        # The axial launch hits the last inclined face at x=4, y=0 and
        # local z=1/4. A transverse 2D disk test would accept radius four.
        op["r3"] = Q(1,16)
        box = {k:(v,v) for k,v in zip(g.GEOMETRY,(4,0,8,125))}
        options = {"geometry_bounds":box}
        for solve in (g.inner_geometry,g.exact_geometry):
            with self.subTest(solver=solve.__name__):
                self.assertIsNone(solve([0],[(0,0)],100,op,aperture_radius=4,**options))
                self.assertIsNotNone(solve([0],[(0,0)],100,op,aperture_radius=Q(41,10),**options))

    def test_hybrid_lifts_irrational_geometry_without_exact_irregular_rotors(self):
        op = axial() | {"r3":Q(1,16),"v3":Q(1,1024)}
        times, pairs = [0,0,Q(1,10007)], [(3,0),(5,0),(4,0)]
        box = {"bx":(0,0),"by":(0,0),"g":(8,8),"d":(50,200)}
        orient = g._exact_orient
        def equality_times_only(optic,t):
            self.assertEqual(t,0)
            return orient(optic,t)
        with patch.object(g,"_exact_orient",equality_times_only):
            chart = g.hybrid_geometry(times,pairs,1,op,geometry_bounds=box,
                                      aperture_radius=10,reserve=Q(1,16))
        self.assertIsNotNone(chart)
        d = g.algebra._decode(chart["d"])
        self.assertTrue(5*d*d-512*d-16240 == 0 and d>0)

    def test_stock_sub_dyadic_singleton_preserves_free_geometry(self):
        from obstruction import family
        times,pairs,eps,optic,_ = family(contact=True,center=Q(1,3))
        with patch.object(g,"_exact_orient",side_effect=AssertionError("singleton coefficient")):
            chart = g.hybrid_geometry(times,pairs,eps,optic,aperture_radius=RADIUS,reserve=eps/16)
        self.assertIsNotNone(chart)
        self.assertEqual(Q(chart["by"]),Q(1,3))
        proof = stock_result(times,pairs,eps,chart,"pair",exact_contact=False)
        self.assertIsNotNone(proof)
        self.assertTrue(verify(times,pairs,eps,"pair",proof))

    def test_outer_excludes_coupled_rows_and_preserves_uncertain_directions(self):
        op = axial()
        times = [Q(-1,61),Q(5,29)]
        pairs = [(3,2),(-2,3)]
        # Both target squares hit the reachable screen box separately.
        self.assertTrue(all(g.outer_geometry_possible([t],[p],1,op) for t,p in zip(times,pairs)))
        self.assertFalse(g.outer_geometry_possible(times,pairs,1,op))
        self.assertTrue(g.outer_geometry_possible(times,pairs,3,op))
        self.assertFalse(g.outer_geometry_possible([0,0],pairs,1,op))
        op["r3"] = 2
        self.assertTrue(g.outer_geometry_possible(times,pairs,1,op))

    def test_strict_linear_projection_and_nonuniform_bounds(self):
        box = ((Q(-1),Q(1)),(Q(0),Q(0)))
        # The strict and closed constraints touch only at x=0.
        rows = [(True,(0,1,0)),(False,(0,-1,0))]
        self.assertIsNone(g._eliminate(rows,box))
        point = g._eliminate([(True,(0,3,0)),(False,(1,-7,0))],box)
        self.assertEqual(point,[Q(1,14),Q(0)])


if __name__ == "__main__":
    unittest.main()
