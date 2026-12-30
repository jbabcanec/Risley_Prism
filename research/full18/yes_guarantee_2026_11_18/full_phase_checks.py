"""Regression for the phasor construction and observation-only stock receipt path."""
from fractions import Fraction as Q
import json
from math import pi
from pathlib import Path
import sys
from time import perf_counter
import unittest

import numpy as np

if __package__:
    from . import full_phase_proposals as proposal, stock, stock_search
else:
    import full_phase_proposals as proposal
    import stock
    import stock_search


def source_chart(profile,constraint):
    active = (1,3) if profile == "pair" else (1,2,3)
    signs = (-1,1) if profile == "pair" else (1,-1,-1)
    native = stock.bounds.stock_domain(active,signs).chart_at()
    native.update(d=Q(108),g=Q(5),tx=Q(1,29),ty=Q(-1,35),bx=Q(2,3),by=Q(-1,2))
    p = (Q(3,4),Q(-9,10),Q(1,2))
    rates = {"pair": (Q(1,118),Q(-1,167)), "triple":(Q(1,9),Q(-1,7),Q(1,4))}[profile]
    if constraint=="collision":
        rates = (rates[0],)*len(active)
    if constraint=="stationary":
        rates = (rates[0],Q(0),rates[-1]) if len(active)==3 else (rates[0],Q(0))
    for j,r in zip(active,rates):
        native[f"p{j}"] = p[j-1]
        native[f"v{j}"] = r
    return native


def blind_record(profile, constraint, clearance, n=43, *, dilation=1):
    """Create measurements, then discard the scanner before calling the inverse.

    Paired readings at the same timestamp force an effective band of just
    +/-clearance around the target, although the declared tolerance is 0.01 mm.
    """
    native = source_chart(profile,constraint)
    step = 23 if profile=="pair" else 3
    # With a long record, leave a small irregular timing offset unscaled.
    # This separates peaks without producing an exactly aliased uniform clock.
    times = [Q(dilation*step*i+(i%3),20) for i in range(n)]
    bits = max(96,40+clearance.denominator.bit_length()-clearance.numerator.bit_length())
    trace,_ = stock.timed_trace.trace_rays(times,native,bits)
    eps = Q(1,100)
    records = [(t,tuple((v.lower+v.upper)/2 + d*(eps-clearance) for v in hit))
               for t,hit in zip(times,trace) for d in (-1,1)]
    t, y = [t for t,_ in records],[pt for _,pt in records]
    # Guarantee this is a YES before discarding the generating chart, even
    # when measuring a practical miss on a very narrow band.
    assert stock.stock_result(t,y,eps,native,profile,bits=max(160,bits+32),exact_contact=False)
    return t,y,eps


class FullTurnTests(unittest.TestCase):
    def test_resultant_recovers_each_phase_half_and_mirrors(self):
        for phase in np.linspace(-pi,pi,19):
            for lengths in ((7.,4.),(7.,4.,5.)):
                moment = 8.*np.exp(1j*phase)
                outcomes = proposal._angles(moment,lengths)
                self.assertGreaterEqual(len(outcomes),2)
                for phis in outcomes:
                    actual = sum(np.array(lengths)*np.exp(1j*np.array(phis)))
                    self.assertLess(abs(actual-moment),2e-13)

    def test_blind_record(self):
        for profile,structure in (("pair","collision"),("triple","separate"),("triple","stationary")):
            times,pairs,eps = blind_record(profile,structure,Q(1,1000))
            began = perf_counter()
            result = stock_search.fast_yes(times,pairs,eps,profile)
            self.assertIsNotNone(result,(profile,structure))
            self.assertTrue(stock.verify(times,pairs,eps,profile,result))
            print(profile,structure,len(times),"rows",round(perf_counter()-began,3),"s including replay")

    def test_closed_rational_contact_in_either_axis(self):
        from obstruction import family
        times,pairs,eps,_,_ = family(contact=True,center=Q(3,10))
        for rows in (pairs,[(-y,x) for x,y in pairs]):
            result = stock_search.fast_yes(times,rows,eps,"pair")
            self.assertIsNotNone(result)
            self.assertTrue(stock.verify(times,rows,eps,"pair",result))
        # In binary64, subtraction of these decimal endpoints suggests a
        # spurious gap. Moving one rational wall outward by 10^-30 is
        # genuinely infeasible independent of the scanner.
        bad = list(pairs)
        bad[1] = (bad[1][0],bad[1][1]+Q(1,10**30))
        self.assertEqual(list(proposal.proposed_optics(times,bad,eps,"pair")),[])

    def test_noncoincident_tight_bands(self):
        from obstruction import family
        t,y,eps,_,_ = family(bits=256,distinct=True)
        answer = stock_search.fast_yes(t,y,eps,"pair")
        self.assertIsNotNone(answer)
        self.assertTrue(stock.verify(t,y,eps,"pair",answer))

    def test_rank_aware_precision_and_sparse_clock(self):
        if __package__:
            from . import multicoset
        else:
            import multicoset
        tight = blind_record("pair","collision",Q(1,10**32))
        answer = stock_search.fast_yes(*tight,"pair")
        self.assertTrue(answer and stock.verify(*tight,"pair",answer))
        t,y,eps = blind_record("triple","separate",Q(1,1000),dilation=100)
        clock = t[::2]
        self.assertEqual(multicoset._clock(clock,3),(3,Q(45)))
        moved = clock.copy()
        moved[1] += Q(1,10**80)
        self.assertIsNone(multicoset._clock(moved,3))
        answer = stock_search.fast_yes(t,y,eps,"triple")
        self.assertTrue(answer and stock.verify(t,y,eps,"triple",answer))


def stress():
    """Vary only the margin of one stack or the timing of a second stock stack."""
    print("effective_halfwidth_mm  verified_blind_yes  seconds")
    for digits in (3,6,8,10,12,14,16,24,32,64,96):
        t,y,e = blind_record("pair","collision",Q(1,10**digits))
        s = perf_counter()
        result = stock_search.fast_yes(t,y,e,"pair")
        verified = bool(result and stock.verify(t,y,e,"pair",result))
        print(f"1e-{digits:<2}                   {str(verified):<6}          {perf_counter()-s:.3f}")
    print("time_span_s  verified_blind_yes  seconds  alias_diagnostics")
    for ratio in (1,100,3000):
        t,y,e = blind_record("triple","separate",Q(1,1000),dilation=ratio)
        started = perf_counter()
        info = {}
        result = None
        for chart in proposal.proposed_optics(t,y,e,"triple",diagnostics=info):
            result = stock_search.fit_at(t,y,e,"triple",chart)
            if result:
                break
        verified = bool(result and stock.verify(t,y,e,"triple",result))
        print(float(max(t)-min(t)),verified,round(perf_counter()-started,3),info)
        if ratio==3000:
            root = Path(__file__).resolve().parent
            disk = stock.public.read_workpiece(root/"sparse_clock_workpiece.json",extra_models=(stock.MODEL,))
            assert tuple(t)==tuple(disk[0]) and tuple(y)==tuple(disk[1]) and e==disk[2]
            receipt = json.loads((root/"sparse_clock_witness.json").read_text(encoding="utf-8"))
            assert stock.verify(*disk,"triple",receipt)


def write_sparse():
    t,y,e = blind_record("triple","separate",Q(1,1000),dilation=3000)
    root = Path(__file__).resolve().parent
    payload = {"model":stock.MODEL,"epsilon":str(e),
               "timestamps":[str(v) for v in t],"observations":[list(map(str,row)) for row in y]}
    receipt = stock.stock_result(t,y,e,source_chart("triple","separate"),"triple",bits=160)
    assert stock.verify(t,y,e,"triple",receipt)
    for filename,record in (("sparse_clock_workpiece",payload),("sparse_clock_witness",receipt)):
        (root/(filename+".json")).write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    if sys.argv[1:]==["--stress"]:
        stress()
    elif sys.argv[1:]==["--write-sparse"]:
        write_sparse()
    else:
        unittest.main()
