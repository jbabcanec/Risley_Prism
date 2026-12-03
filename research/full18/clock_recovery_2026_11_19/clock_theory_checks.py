"""Independent exact checks of the rotor cover and its positive-margin stock fallback."""

from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import ceil
import random
import unittest

import clock_theory as c
import stock


def distance(turns):
    return abs(turns-round(turns))


class ClockCoverChecks(unittest.TestCase):
    def test_exact_alias_group(self):
        for times in ([],[-2],[-2,-2,-2]):
            self.assertIsNone(c.alias_period(times))
        offsets = [0, 6, 10, 15, 15, 0]
        times = [Q(5,3)+Q(m,21) for m in offsets]
        self.assertEqual(c.alias_period(times),21)
        for numerator in range(-40,41):
            for denominator in range(1,8):
                shift = Q(numerator,denominator)
                same = all((shift*(t-times[0])).denominator == 1 for t in times)
                self.assertEqual(same,(shift/21).denominator == 1)

    def test_lifted_cells_against_integer_enumeration(self):
        unit = [Q(i,4) for i in range(5)]
        hz = [Q(i,3) for i in range(-6,7)]
        for H in (Q(2,7),Q(1),Q(13,3)):
            for U,F in product(combinations_with_replacement(unit,2),
                               combinations_with_replacement(hz,2)):
                u0,u1 = U
                lo,hi = F
                physical = c.cell_frequency(H,U,F)
                winds = [k for k in range(-11,12)
                         if max(lo,(k+u0)/H) <= min(hi,(k+u1)/H)]
                self.assertEqual(physical is not None,bool(winds))
                if winds:
                    self.assertTrue(lo <= physical <= hi)
                    self.assertTrue(any(u0 <= H*physical-k <= u1 for k in winds))
        # The number of windings within this one cell has 401 decimal digits.
        H = 10**400
        q = c.cell_frequency(H,(Q(1,3),Q(1,3)),(-2,2))
        self.assertEqual((q*H)%1,Q(1,3))

    def test_ragged_exact_clocks_and_rate_endpoints(self):
        rng = random.Random(2)
        cap = Q(2)
        rates = [-cap,cap,Q(0)]+[Q(rng.randrange(-20000,20001),10000) for _ in range(100)]
        eta = Q(1,41)
        for n in (0,1,3,17,201):
            for H in (Q(7,80),Q(7,2),Q(719),Q(10**16,3)):
                epoch = Q(-869,13)
                times = [epoch+H*rng.randrange(-68,93)+Q(rng.randrange(21),71) for _ in range(n)]
                times = times[::-1]+times[:3]
                clock = c.decompose(times,H)
                self.assertEqual(times,[clock.origin+m*H+e for m,e in zip(clock.indices,clock.offsets)])
                for f in rates:
                    cover = c.speed_cover(clock,cap,eta)
                    q = cover.representative(f)
                    self.assertTrue(-cap <= q <= cap)
                    self.assertTrue(all(distance((q-f)*(t-clock.origin)) <= eta for t in times))
        exact = c.decompose([0,10**300,3*10**300],10**300)
        net = c.speed_cover(exact,2,eta)
        self.assertEqual(net.cell_count,ceil(exact.max_index/eta))
        self.assertTrue(net.uses_lift)
        for f in (-2,Q(-1,7),0,Q(1,11),2):
            q = net.representative(f)
            self.assertTrue(all(distance((q-f)*m*exact.period) <= eta for m in exact.indices))

    def test_two_scale_bound_and_native_realization(self):
        eta = Q(1,100)
        rng = random.Random(19)
        for H in (450,45000,4500000):
            times = [i*H+Q(i%3,20) for i in range(43)]
            clock = c.decompose(times)
            self.assertEqual((clock.period,clock.max_index,clock.max_offset),(H,21,Q(1,20)))
            net = c.speed_cover(clock,2,eta)
            self.assertEqual(net.cell_count,168000)
            for _ in range(50):
                u,s = Q(rng.randrange(201),201),Q(rng.randrange(-1000,1001),500)
                q,err = c.project_lift(clock,u,s,2)
                self.assertTrue(abs(q) <= 2)
                self.assertEqual((H*q-u).denominator,1)
                self.assertLessEqual(err,clock.max_offset/H)
                self.assertTrue(all(distance(q*(t-clock.origin)-m*u-s*e) <= err
                                    for t,m,e in zip(times,clock.indices,clock.offsets)))
        self.assertIsNone(c.project_lift(c.decompose([0,1]),Q(1,2),0,Q(1,100)))
        # Independent high-precision brackets enclose the true native tangent.
        # Clip only toward zero so rates right on the real cap remain physical.
        for f,T in product((-2,-c.bounds.SLOW_CAP,Q(0),Q(1,327),c.bounds.SLOW_CAP,2),
                           (Q(3,7),Q(10**30))):
            q = c.native_center(f,T,Q(1,10**14))
            lo,hi = c.bounds._tan_turns(Q(abs(f),40),512)
            self.assertLessEqual(abs(q),lo)
            self.assertLessEqual((hi-abs(q))*T*20/3,Q(1,10**14))
        active = (1,2,3)
        lifted = {j:(Q(j,7),Q((-1)**j*j,5)) for j in active}
        native,variation = c.stock_projection(clock,lifted,2,eta/8)
        radii = {}
        for j,(u,s) in lifted.items():
            q,err = c.project_lift(clock,u,s,2)
            self.assertEqual(native[f"v{j}"],c.native_center(q,clock.time_radius,eta/8))
            radii[f"p{j}"] = Q(22,7)*(err+eta/8)
        self.assertEqual(variation,c.bounds.forward_modulus(0,radii,active))

    def test_margin_budget_and_fallback(self):
        delta = Q(1,1000)
        clock = c.decompose([12,12,12+10**18,12+10**18*2])
        for active in ((1,2),(1,3),(2,3),(1,2,3)):
            plan = c.stock_plan(clock,active,(-1,)*len(active),delta)
            self.assertTrue(plan.speed.uses_lift)
            radii = {k:plan.domain.axes[k].covering_radius(count)
                     for k,count in plan.shape_counts.items()}
            for j in active:
                radii[f"p{j}"] += Q(22,7)*plan.turn_budget
            movement = c.bounds.forward_modulus(0,radii,active)
            self.assertLessEqual(movement.screen,plan.transfer.measurement_slack/2)
            self.assertLessEqual(c._face(movement),plan.transfer.aperture_slack/2)
        for times,H in (([10001,10002,10004],2),([12,12+10**18,12+10**18*2],10**18)):
            # The second schedule forces the lifted branch in the optical solver.
            rows = [(0,0)]*len(times)
            receipt,n = c.cover_witness(times,rows,100,"triple",1,period=H,max_nodes=1)
            self.assertEqual(n,1)
            self.assertTrue(stock.verify(times,rows,100,"triple",receipt))
            self.assertFalse(stock.verify(times,[(400,400)]*len(rows),100,"triple",receipt))
        far = [(10**8,10**8)]*3
        self.assertEqual(c.cover_witness([7,8,12],far,1,"pair",Q(1,2)),(None,12))
        self.assertEqual(c.cover_witness([7,8,12],far,1,"pair",Q(1,2),max_nodes=0),(None,0))

    def test_exact_hertz_and_phase_survive_projection(self):
        import numpy as np
        import full_phase_proposals as bench
        import timed_trace
        slots = (0,1,2)
        rates = {0:Q(4,3),1:Q(-7,9),2:Q(2)}
        x = np.zeros(18)
        x[3:6] = bench.SLOPE
        x[6:9] = [0,np.pi/2,3*np.pi/4]
        x[9:12] = bench.N
        x[12:14] = 100,8
        original = bench._chart(x,slots,0,Q(2))
        ctx = c.bounds.DyadicContext(512)
        # Ordinary binary64 Hertz/tangent conversion loses >1/3 turn here.
        old_v = Q.from_float(float(np.tan(np.pi*float(rates[0])/20)))
        loss = (20*timed_trace.small_atan(ctx,old_v)/ctx.pi()-rates[0])*10**16
        self.assertTrue(Q(1,3)<loss.lower+2<loss.upper+2<Q(3,8))
        for epoch in (Q(0),Q(3,16),Q(10**35,11)+Q(7,16)):
            times = (epoch,epoch+Q(1,5),epoch-10**16,-epoch)
            budget = Q(1,2**80)
            chart = c.native_chart_at_zero(x,slots,rates,epoch,max(map(abs,times)),2,budget)
            self.assertTrue(stock._admits_rational_optics(chart,"triple"))
            for j in slots:
                r,p,v = (f"{k}{j+1}" for k in "rpv")
                phase = original[p]
                sign = 1 if original[r]>0 else -1
                phase_x,phase_y = sign*(1-phase**2)/(1+phase**2),sign*2*phase/(1+phase**2)
                hits = timed_trace.timed_rotors(ctx,chart[p],chart[v],times)
                sign = 1 if chart[r]>0 else -1
                for t,(cosine,sine) in zip(times,hits):
                    s,h = ctx.sincos_turns(rates[j]*(t-epoch))
                    dx = sign*cosine-(h*phase_x-s*phase_y)
                    dy = sign*sine-(s*phase_x+h*phase_y)
                    self.assertLess(max(abs(z) for a in (dx,dy) for z in (a.lower,a.upper)),7*budget)
        # Exact cosine zero is a shared phase-chart seam.
        seam,sign = c._phase_at_zero((Q(0),1),Q(1,4),Q(1,2**90))
        self.assertEqual(sign*seam,1)

    def test_minimax_phase_center_bounds(self):
        from clock_winding import centered_phase_rate
        cases = (
            # Conflicting equal clock intervals give optimum 1/3 of the half-width.
            ((1,1),((-Q(1,4),Q(1,4)),(0,Q(1,4))),(-Q(1,2),Q(1,2)),0,Q(1,3)),
            # The initial winding pair (1,1) has its own nonzero minimum;
            # both phases are exactly centered at a different physical winding.
            ((2,3),((-Q(1,4),Q(1,4)),(-Q(1,4),Q(1,4))),(-1,1),Q(2,5),0),
            # The global optimum occurs on a negative closed motor cap.
            ((1,),((Q(2,5),Q(4,5)),),(-Q(1,3),Q(1,3)),-Q(1,3),Q(1,3)),
            # A zero-width phase fixes the only feasible rate in this interval.
            ((2,1),((Q(1,2),Q(1,2)),(Q(1,4),Q(3,4))),(0,Q(1,3)),Q(1,4),1),
        )
        for g,bands,caps,initial,optimum in cases:
            rate,low,high = centered_phase_rate(g,bands,caps,initial)
            self.assertTrue(low <= optimum <= high and high-low <= Q(1,2**16))
            for gj,(a,b) in zip(g,bands):
                self.assertLessEqual(distance(rate*gj-(Q(a)+b)/2),high*(Q(b)-a)/2)

    def test_large_span_interlaced_optical_recovery(self):
        import numpy as np
        import coset_recovery
        import stock_search
        bench = coset_recovery.bench
        H = 10**16
        times = [Q(23,11)+i*H+(0,3,-2)[i%3] for i in range(43)]
        point = np.zeros(18)
        point[3:6],point[6:9],point[9:12] = bench.SLOPE,(.21,2.7,-1.1),bench.N
        point[12:] = (119,5.75,.009,-.006,.4,-.1)
        rates = {0:Q(4,3)+Q(1,7*H),1:-Q(2,5)-Q(2,13*H),2:Q(7,11)+Q(1,17*H)}
        planted = c.native_chart_at_zero(point,(0,1,2),rates,0,max(times),2)
        rays = stock.timed_trace.trace_rays(times,planted,256)
        self.assertIsNotNone(rays)
        rows = [tuple(Q(round(10**8*a.midpoint),10**8) for a in hit) for hit in rays[0]]
        eps = Q(1,100)
        self.assertTrue(stock.stock_result(times,rows,eps,planted,"triple"))
        receipt = None
        for chart in coset_recovery.proposed_interlaced(times,rows,eps,"triple"):
            receipt = stock_search.fit_at(times,rows,eps,"triple",chart)
            if receipt:
                break
        self.assertTrue(receipt and stock.verify(times,rows,eps,"triple",receipt))


if __name__ == "__main__":
    unittest.main()
