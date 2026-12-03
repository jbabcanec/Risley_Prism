"""Exact winding regression and public optical replay on large-offset clocks."""
from fractions import Fraction as Q
from math import ceil, floor
from random import Random
import unittest

from clock_winding import phase_box_rate


def admits(rate, generators, bands):
    return all(ceil(g*rate-b) <= floor(g*rate-a) for g,(a,b) in zip(generators,bands))


def endpoints_oracle(generators, bands, limits):
    # Any nonempty closed feasible rate interval contains a cap or a band endpoint.
    low,high = limits
    points = {low,high}
    for g,(a,b) in zip(generators,bands):
        for wall in (a,b):
            for winding in range(ceil(g*low-wall),floor(g*high-wall)+1):
                points.add((winding+wall)/g)
    return any(admits(f,generators,bands) for f in points)


class WindingTests(unittest.TestCase):
    def test_rational_oracle(self):
        rng = Random(1911)
        limits = (Q(-7,6),Q(2,3))
        for _ in range(120):
            size = rng.randrange(1,6)
            generators = [Q(rng.randrange(1,17),rng.randrange(1,10)) for _ in range(size)]
            lows = [Q(rng.randrange(-10,12),12) for _ in generators]
            bands = [(a,a+Q(rng.randrange(0,6),12)) for a in lows]
            f = phase_box_rate(generators,bands,limits)
            self.assertEqual(f is not None,endpoints_oracle(generators,bands,limits))
            if f is not None:
                self.assertTrue(limits[0] <= f <= limits[1] and admits(f,generators,bands))

    def test_exact_large_windings(self):
        ticks = [10**70+1,10**70+9,2*10**70+3]
        g = [Q(n,73) for n in ticks]
        truth = Q(-5,17)
        phase = [(truth*t)%1 for t in g]
        bands = [(v,v) for v in phase]
        self.assertEqual(phase_box_rate(g,bands,(-1,1)),truth)
        bands[-1] = (phase[-1]+Q(1,2),)*2
        self.assertIsNone(phase_box_rate(g,bands,(-1,1)))

    def test_seams_closed_caps_and_empty_schedule(self):
        self.assertEqual(phase_box_rate([],[],(-1,1)),0)
        g = [Q(2,3),Q(5)]
        bands = [(Q(1,3),Q(1,2)),(Q(-1,2),Q(-1,2))]
        self.assertEqual(phase_box_rate(g,bands,(0,Q(1,2))),Q(1,2))
        self.assertIsNone(phase_box_rate(g,bands,(0,Q(499,1000))))
        self.assertTrue(admits(phase_box_rate(g,[(-1,1),(Q(-1,8),Q(1,8))],(-1,1)),
                               g,[(-1,1),(Q(-1,8),Q(1,8))]))

    def test_large_offsets_public_solve(self):
        from phase_lift_checks import cases,pattern
        import stock
        import stock_search
        chart = list(cases())[1][2]
        eps = Q(1,100)
        for period,offsets in [(450,[0,3,-2]), (10000,[0,3,-2]), (175,[0,Q(11,7),Q(-3,8)])]:
            times = [Q(31,17)+period*i+offsets[i%3] for i in range(66)]
            clock,points = pattern(chart,times,eps,Q(1,1000))
            self.assertTrue(stock.stock_result(clock,points,eps,chart,"triple"))
            diagnostics = {}
            hit = stock_search.fast_yes(clock,points,eps,"triple",diagnostics=diagnostics)
            self.assertTrue(hit and stock.verify(clock,points,eps,"triple",hit))
            self.assertGreater(diagnostics.get("interlaced_charts_tried",0),0)
            moved = list(points)
            moved[0] = (moved[0][0]+2*eps,moved[0][1])
            self.assertFalse(stock.verify(clock,moved,eps,"triple",hit))

    def test_sampled_initialization_checks_all_observations(self):
        from phase_lift_checks import cases,pattern
        import stock
        import stock_search
        chart = next(s[2] for s in cases() if s[1] == "triple")
        eps = Q(1,100)
        times = [Q(4,11)+37*i+Q(((3*i+2)*i)%97,7051) for i in range(321)]
        clock,points = pattern(chart,times,eps,Q(1,1000))
        hit = stock_search.fast_yes(clock,points,eps,"triple")
        self.assertTrue(hit and stock.verify(clock,points,eps,"triple",hit))
        shifted = [t-Q(hit.get("phase_origin_s",0)) for t in clock]
        bad = list(points)
        bad[-1] = (bad[-1][0]+1,bad[-1][1])
        self.assertIsNone(stock.stock_result(shifted,bad,eps,hit["chart_exact"],"triple",exact_contact=False))


if __name__ == "__main__":
    unittest.main()
