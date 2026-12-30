"""Blind nonperiodic sparse-clock, integer-lattice and spectral collision tests."""
from fractions import Fraction as Q
from itertools import combinations,permutations
from contextlib import nullcontext
from math import gcd
from random import Random
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import torus_recovery as torus
else:
    import torus_recovery as torus
# The public stock entry point registers the standalone research-check modules.
import stock
from phase_lift_checks import cases, pattern, settings, stock_search


def replay(profile,source,clock):
    eps = Q(1,100)
    times,pairs = pattern(source,clock,eps,Q(1,1000))
    assert stock.stock_result(times,pairs,eps,source,profile)
    stats = {}
    for chart in torus.proposed_torus(times,pairs,eps,profile,diagnostics=stats):
        result = stock_search.fit_at(times,pairs,eps,profile,chart)
        if result:
            return stock.verify(times,pairs,eps,profile,result),stats
    return False,stats


def boundary_record(seed):
    """Independently vary aperture-safe hardware, lattice, realized band margins."""
    rng = Random(140021+seed)
    profile = "pair" if seed%3==0 else "triple"
    active = rng.choice(((1,2),(1,3),(2,3))) if profile=="pair" else (1,2,3)
    signs = tuple(rng.choice((-1,1)) for _ in active)
    domain = stock.bounds.stock_domain(active,signs)
    source = domain.chart_at()
    for k in active:
        for name in ("r","p","v"):
            key = f"{name}{k}"
            axis = domain.axes[key]
            fraction = Q(rng.randrange(1,1024),1024)
            source[key] = axis.inner_lo+fraction*(axis.inner_hi-axis.inner_lo)
    source.update(d=Q(rng.randrange(85,125)),g=Q(rng.randrange(3,10)),
                  tx=Q(rng.randrange(-20,21),1000),ty=Q(rng.randrange(-20,21),1000))
    total = 24+3*(seed%12)
    coarse = rng.randrange(90,650)
    denominator = rng.randrange(3,8)
    clock = [Q(9,17)+coarse*i+Q(rng.randrange(-33,34),denominator)
             for i in range(total) if i%11!=3]
    eps,width = Q(1,100),Q(1,1000)
    times,pairs = pattern(source,clock,eps,width)
    for j in range(0,len(times),2):
        shift = tuple(rng.choice((-1,1))*Q(999,1000)*width for _ in (0,1))
        for row in (j,j+1):
            pairs[row] = tuple(x+dx for x,dx in zip(pairs[row],shift))
    assert stock.stock_result(times,pairs,eps,source,profile)
    return times,pairs,eps,profile


def boundary_sweep(seed,*,public=False,minimax=True):
    times,pairs,eps,profile = boundary_record(seed)
    start = perf_counter()
    if public:
        baseline = nullcontext() if minimax else patch("closed_band.propose",return_value=None)
        with baseline:
            result = stock_search.fast_yes(times,pairs,eps,profile)
    else:
        result = None
        for chart in torus.proposed_torus(times,pairs,eps,profile):
            result = stock_search.fit_at(times,pairs,eps,profile,chart,polish_optics=minimax)
            if result:
                break
    if result:
        assert stock.verify(times,pairs,eps,profile,result)
    return profile,len(set(times)),bool(result),round(perf_counter()-start,3)


class TorusTests(unittest.TestCase):
    def test_row_lattice(self):
        # Integer offsets correlated with the coarse ticks have a proper
        # sublattice before re-basing. The reduced features span all of Z².
        clock = [Q(1000*i+(i%2)+4*((7*i*i+9*i)%9)+3) for i in range(65)]
        generators,features,epoch = torus.clock_plane(clock)
        self.assertEqual(generators,(Q(999),Q(2)))
        determinants = [int(a*d-b*c) for (a,b),(c,d) in combinations(features,2)]
        self.assertEqual(gcd(*determinants),1)
        for t,(n,l) in zip(clock,features,strict=True):
            self.assertEqual(t-epoch,int(n)*generators[0]+int(l)*generators[1])

    def test_resolved_coarse_collision(self):
        rng = Random(7073)
        features = np.array([(i,rng.randrange(43)) for i in range(57)])
        phase = np.array([[.129,-.17],[.129,.263]])
        observed = .2+.4j + np.exp(2j*np.pi*features@phase.T)@np.array([.7-.2j,-.6+.4j])
        found,_ = torus._tones(features,np.column_stack((observed.real,observed.imag)),2)
        error = min(np.max(abs((found.T[list(p)]-phase+.5)%1-.5)) for p in permutations(range(2)))
        self.assertLess(error,1e-6)

    def test_large_nonrepeating_offsets(self):
        source = list(cases())[1][2]
        clock = [Q(13,11)+70*i+Q((5*i*i+11*i)%79,5) for i in range(47)]
        verified,stats = replay("triple",source,clock)
        self.assertTrue(verified)
        self.assertEqual(stats["torus_generators"],["70","1/5"])

    def test_random_dropped_pair(self):
        rng = Random(125)
        source = list(cases())[0][2]
        clock = [Q(5,17)+192*i+Q(rng.randrange(-35,36),2) for i in range(75) if i%11!=3]
        self.assertTrue(replay("pair",source,clock)[0])

    def test_other_stock_and_clock(self):
        rng = Random(7516)
        source = settings((1,2,3),(-1,1,-1),(Q(17,123),Q(-8,121),Q(2,45)),
                          (Q(5,21),-Q(1,3),Q(4,7)))
        clock = [Q(2,19)+53*i+Q(rng.randrange(60),5) for i in range(57) if i%7!=2]
        self.assertTrue(replay("triple",source,clock)[0])

    def test_large_lattice_is_declined(self):
        clock = [Q(149)*i+Q(2**i,2**50) for i in range(32)]
        self.assertIsNone(torus.clock_plane(clock))

    def test_minimax_meets_true_bands(self):
        self.assertFalse(boundary_sweep(11,minimax=False)[2])
        self.assertTrue(boundary_sweep(11,minimax=True)[2])

    def test_refined_minimax_rows(self):
        source = list(cases())[1][2]
        clock = [Q(i,8) for i in range(293)]
        eps,width = Q(1,100),Q(1,1000)
        times,pairs = pattern(source,clock,eps,width)
        rng = Random(95)
        for j in range(0,len(times),2):
            shift = tuple(rng.choice((-1,1))*Q(999,1000)*width for _ in (0,1))
            for row in (j,j+1):
                pairs[row] = tuple(x+dx for x,dx in zip(pairs[row],shift))
        nearby = source.copy()
        nearby["p1"] += Q(1,24000)
        self.assertFalse(stock_search.fit_at(times,pairs,eps,"triple",nearby,numeric=False,polish_optics=True))
        result = stock_search.fit_at(times,pairs,eps,"triple",nearby,polish_optics=True)
        self.assertTrue(stock.verify(times,pairs,eps,"triple",result))


if __name__=="__main__":
    if sys.argv[1:] in (["--sweep"],["--public-sweep"],["--before-sweep"],["--public-before-sweep"]):
        for seed in range(1,17):
            print(seed,*boundary_sweep(seed,public="public" in sys.argv[1],
                                       minimax="before" not in sys.argv[1]),flush=True)
    else:
        unittest.main()
