"""Deterministic checks of the stock-range margins, sensitivity and covering geometry."""

from fractions import Fraction as Q
from itertools import combinations
from math import prod
import unittest

if __package__:
    from . import range_bound as b
else:
    import range_bound as b
from timed_trace import timed_rotors


def directed_trace(chart, t):
    """Independent directed replay via successive tilted-plane intersections.

    The normal kick is computed by subtraction of square roots, separately
    from the positive-denominator formula used to derive the uniform bound.
    Return closed intervals for each 3D face radius and for the screen.
    """
    ctx = b.DyadicContext(192)
    s = {k: ctx.interval(v) for k, v in chart.items()}
    x, y = s["bx"]+6*s["tx"], s["by"]+6*s["ty"]
    h = 1/(1+s["tx"]*s["tx"]+s["ty"]*s["ty"]).sqrt()
    qx, qy = s["tx"]*h, s["ty"]*h
    faces = []
    def norm(*coordinates):
        # On non-point intervals ordinary products can straddle zero.
        norm2 = sum((c*c for c in coordinates), ctx.interval(0))
        return ctx.interval(max(0,norm2.lower), norm2.upper).sqrt()

    for j in (1,2,3):
        n, r = s[f"n{j}"], s[f"r{j}"]
        co, si = timed_rotors(ctx,chart[f"p{j}"],chart[f"v{j}"],[t])[0]
        ux, uy = r*co, r*si
        H = (n*n-qx*qx-qy*qy).sqrt()
        P = H-ux*qx-uy*qy
        w = 1+r*r
        S = (P*P-w*(n*n-1)).sqrt()
        k = (P-S)/w
        z = H-k
        faces.append(norm(x,y))
        flight = (3+ux*x+uy*y)/P
        x, y = x+flight*qx, y+flight*qy
        faces.append(norm(x,y,ux*x+uy*y))
        qx, qy = qx+k*ux, qy+k*uy
        air = (s["d" if j==3 else "g"]-ux*x-uy*y)/z
        x, y = x+air*qx, y+air*qy
    return (x,y), faces


def sup_difference(a, c):
    return max(abs(a.lower - c.upper), abs(a.upper - c.lower))


class StockRangeTests(unittest.TestCase):
    def test_entire_stock_direction_and_traversal_ranges(self):
        for active in (*combinations((1,2,3),2),(1,2,3)):
            stages = b.stage_bounds(active)
            for s in stages:
                self.assertGreater(s.glass_axial, Q(1374,1000))
                self.assertGreater(s.incoming_normal, Q(1331,1000))
                self.assertGreater(s.outgoing_normal, Q(685,1000))
                self.assertGreater(s.air_axial, Q(732,1000))
                self.assertGreater(s.glass_height_min, Q(259,1000))
                self.assertGreater(s.air_height_min, Q(205,1000))
        # Full optical validity doesn't guarantee a finite clear aperture.
        # This launch is admissible. The entrance radius is sqrt(2)*7.7 mm.
        domain = b.stock_domain()
        self.assertGreater(domain.axes["tx"].inner_hi, Q(9,20))
        self.assertGreater(2*(5 + 6*Q(9,20))**2, Q(1004,100)**2)

    def test_reference_geometry_supplies_uniform_aperture_slack(self):
        for active in (*combinations((1,2,3),2),(1,2,3)):
            domain = b.stock_domain(active)
            transfer = b.interiorize(Q(1,100),active)
            self.assertLess(transfer.reference_radius_upper,Q(7691,1000))
            self.assertLess(transfer.reference_screen_displacement_upper,184)
            self.assertGreater(transfer.aperture_slack, 0)
            self.assertGreaterEqual(transfer.measurement_slack,Q(1,200))
            chart = domain.chart_at()
            chart.update(tx=Q(45,100),ty=Q(-45,100),d=195,g=12,bx=4,by=3)
            chart["p"+str(active[0])] = Q(-7,8)
            ref = chart | b.reference_geometry(chart)
            mixed = chart | {k:chart[k]+transfer.fraction*(ref[k]-chart[k]) for k in b.GEOMETRY}
            a,_ = directed_trace(chart,Q(1,7))
            c,faces = directed_trace(ref,Q(1,7))
            m,_ = directed_trace(mixed,Q(1,7))
            self.assertLess(max(f.upper for f in faces),transfer.reference_radius_upper)
            for left,right,h in zip(a,c,m):
                lo = (1-transfer.fraction)*left.lower+transfer.fraction*right.lower
                hi = (1-transfer.fraction)*left.upper+transfer.fraction*right.upper
                self.assertLessEqual(lo,h.upper)
                self.assertGreaterEqual(hi,h.lower)

    def test_closed_hardware_endpoints_and_gauges(self):
        domain = b.stock_domain((1,3), signs=(1,-1), speed_cap=2, bits=64)
        fine = b.stock_domain((1,3), signs=(1,-1), speed_cap=2, bits=160)
        for name, axis in domain.axes.items():
            self.assertLessEqual(axis.outer_lo, fine.axes[name].outer_lo)
            self.assertGreaterEqual(axis.inner_lo, fine.axes[name].inner_lo)
            self.assertLessEqual(axis.inner_hi, fine.axes[name].inner_hi)
            self.assertGreaterEqual(axis.outer_hi, fine.axes[name].outer_hi)
            for n in (1,2,17):
                radius = axis.covering_radius(n)
                self.assertLessEqual(axis.midpoint(0,n)-axis.outer_lo,radius)
                self.assertLessEqual(axis.outer_hi-axis.midpoint(n-1,n),radius)
        self.assertEqual(domain.axes["r1"], domain.axes["r3"].reflected())
        self.assertEqual(domain.chart_at()["v2"], 0)
        self.assertEqual(domain.chart_at()["n2"],b.INDEX)
        # For 2 Hz v=tan(pi/10); compare against the exact isolating polynomial.
        axis = domain.axes["v1"]
        poly = lambda v: 1-10*v*v+5*v**4
        self.assertGreater(poly(axis.inner_hi),0)
        self.assertLess(poly(axis.outer_hi),0)
        with self.assertRaises(ValueError):
            axis.cells(axis.edge_error)
        self.assertEqual(len(list(domain.grid({"d":2,"r3":3}))),6)
        for bad in ((1,1), (4,1), (True,2)):
            with self.assertRaises(ValueError):
                b.stock_domain(bad)

    def test_endpoint_guard_preserves_cover_count_order(self):
        # This positive radius exceeds the endpoint uncertainty by only
        # 10^-12 relatively. Subtracting it directly would need over 10^14
        # cells despite an inner-axis length of one millimetre.
        error = Q(1,1000)
        coarse = b.Axis(-error,0,1,1+error)
        radius = error*(1+Q(1,10**12))
        with self.assertRaisesRegex(ValueError,"endpoint precision"):
            coarse.cells(radius)
        fine = b.Axis(-error/4,0,1,1+error/4)
        count = fine.cells(radius)
        self.assertLessEqual(count,1000)
        self.assertLessEqual(fine.covering_radius(count),radius)

    def test_full_phase_modulus_and_moving_face_radius(self):
        domain = b.stock_domain(signs=(-1,1,-1))
        x = domain.chart_at()
        x.update(p1=Q(7,8),p2=Q(-11,12),p3=Q(1),v1=Q(1,10),v2=Q(-1,10),
                 v3=Q(0),tx=Q(43,100),ty=Q(-44,100),bx=Q(5),by=Q(-4),d=Q(190),g=Q(14))
        y = x.copy()
        for key, diff in {"p1":Q(-1,1000),"p3":Q(-1,1000),"v1":Q(1,40000),"v3":Q(-1,50000),
                          "r1":Q(-1,100000),"tx":Q(1,10000),"g":Q(1,100),"d":Q(-1,100)}.items():
            y[key] += diff
        delta = {key:abs(y[key]-x[key]) for key in x}
        for t in (Q(-13,4), Q(0), Q(37,11)):
            pred = b.forward_modulus(abs(t),delta)
            a, f1 = directed_trace(x,t)
            c, f2 = directed_trace(y,t)
            for aa, cc in zip(a,c,strict=True):
                self.assertLess(sup_difference(aa,cc),pred.screen)
            for stage in range(3):
                # The entrance of the first prism has nonzero launch-slope perturbation.
                self.assertLess(sup_difference(f1[2*stage],f2[2*stage]),pred.entrance_radius[stage])
                self.assertLess(sup_difference(f1[2*stage+1],f2[2*stage+1]),pred.exit_radius[stage])
            linear = b.forward_modulus(abs(t),delta,linear=True)
            self.assertLessEqual(pred.screen, linear.screen)
            self.assertEqual(linear.screen, sum(v*b.forward_modulus(abs(t),{k:1},linear=True).screen
                                                 for k,v in delta.items() if v))
        self.assertEqual(b.forward_modulus(170,{}).screen,0)
        self.assertEqual(b.forward_modulus(0,{"v1":1}).screen,0)
        self.assertEqual(b.forward_modulus(400,{"r1":1, "v1":1}, active=(2,3)).screen,0)

    def test_net_charges_physical_endpoints_and_optional_aperture(self):
        domain = b.stock_domain()
        for profile in (False,True):
            counts,size,error = b.cover_counts(domain,120,Q(1,100),profile_geometry=profile,
                                               aperture_slack=Q(1,10))
            self.assertEqual(size,prod(counts.values()))
            self.assertEqual(bool(set(counts)&set(b.GEOMETRY)), not profile)
            radii = {k:domain.axes[k].covering_radius(v) for k,v in counts.items()}
            check = b.forward_modulus(120,radii)
            self.assertEqual(check.screen,error)
            self.assertLessEqual(error,Q(1,200))
            self.assertLessEqual(max(*check.entrance_radius,*check.exit_radius),Q(1,20))
        with self.assertRaises(ValueError):
            b.cover_counts(domain,10,0)
        with self.assertRaises(ValueError):
            b.forward_modulus(10,{"n2":Q(1,100)})


if __name__ == "__main__":
    unittest.main()
