"""Independent observation-only and derivative checks for integer-turn correction."""
from fractions import Fraction as Q
from itertools import islice
from random import Random
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import alias_correction as ac
else:
    import alias_correction as ac
import stock
import stock_search


def generated_record(seed):
    """Change optical settings, physical slot placement, offsets and cadence together."""
    rng = Random(seed)
    profile = "pair" if seed % 3 == 0 else "triple"
    active = rng.choice([(1,2),(1,3),(2,3)]) if profile == "pair" else (1,2,3)
    signs = tuple(rng.choice([-1,1]) for _ in active)
    source = stock.bounds.stock_domain(active,signs).chart_at()
    source.update(d=Q(rng.randrange(850,1300),10),g=Q(rng.randrange(30,100),10),
                  tx=Q(rng.randrange(-20,20),900),ty=Q(rng.randrange(-20,20),900),
                  bx=Q(rng.randrange(-20,20),10),by=Q(rng.randrange(-20,20),10))
    for j in active:
        source[f"p{j}"] = Q(rng.randrange(-75,76),80)
        source[f"v{j}"] = Q(rng.choice([-1,1])*rng.randrange(10,75),
                             350 if profile=="triple" else 7000)
    count = seed%4+2
    offsets = [Q(rng.randrange(-10,10),40) for _ in range(count)]
    period = 500 if seed%2 == 0 else 1000
    schedule = [i*period+offsets[i%count]-offsets[0] for i in range(60)]
    trace,_ = stock.timed_trace.trace_rays(schedule,source,100)
    eps,width = Q(1,100),Q(1,1000)
    records = [(t,tuple(a.midpoint+sign*(eps-width) for a in xy))
               for t,xy in zip(schedule,trace,strict=True) for sign in (-1,1)]
    times,pairs = zip(*records)
    if not stock.stock_result(times,pairs,eps,source,profile):
        raise ValueError("source does not certify record")
    return times,pairs,eps,profile


def run_record(record):
    times,pairs,eps,profile = record
    for index,chart in enumerate(islice(ac.model.proposed_optics(times,pairs,eps,profile),3)):
        if result := stock_search.fit_at(times,pairs,eps,profile,chart):
            return "initial",stock.verify(times,pairs,eps,profile,result),[]
        if index:
            continue
        stats = {}
        for repaired in ac.repaired_charts(times,pairs,eps,profile,chart,diagnostics=stats):
            if result := stock_search.fit_at(times,pairs,eps,profile,repaired):
                return "integer",stock.verify(times,pairs,eps,profile,result), stats["alias_corrections"]
    return "miss",False,[]


class CorrectionTests(unittest.TestCase):
    def test_gapped_clock_identity(self):
        clock = [Q(11*i)+Q(i%4,20) for i in (0,1,2,4,5,6,7,9,10,11)]
        period, offsets = ac.clock_coordinates(clock)
        for center in (0,3):
            for t,u in zip(clock,offsets):
                for m in (-9,0,13):
                    phase_error = m*((t-clock[center])-(u-offsets[center]))/period
                    self.assertEqual(phase_error.denominator,1)

    def test_saved_workpiece(self):
        path = ac.STOCK/"sparse_clock_workpiece.json"
        record = stock.public.read_workpiece(path,extra_models=(stock.MODEL,))
        mode,verified,steps = run_record((*record,"triple"))
        self.assertEqual((mode,verified),("integer",True))
        self.assertTrue(np.max(abs(np.asarray(steps[0])-np.rint(steps[0])))<.02)

    def test_changes_more_than_one_integer(self):
        mode,verified,steps = run_record(generated_record(2))
        self.assertEqual((mode,verified),("integer",True))
        self.assertGreaterEqual(np.count_nonzero(np.rint(steps[0])),2)

    def test_pair(self):
        mode,verified,_ = run_record(generated_record(3))
        self.assertEqual((mode,verified),("integer",True))

    def test_integrated_fallback(self):
        path = ac.STOCK/"sparse_clock_workpiece.json"
        record = stock.public.read_workpiece(path,extra_models=(stock.MODEL,))
        stats = {}
        with patch.object(stock_search,"import_module",side_effect=ImportError("isolating legacy branch")):
            result = stock_search.fast_yes(*record,"triple",diagnostics=stats)
        self.assertTrue(stock.verify(*record,"triple",result))
        self.assertEqual(stats["charts_tried"],1)
        self.assertEqual(len(stats["alias_corrections"]),1)
        self.assertIn(stats["turn_charts_tried"],(1,2))

    def test_later_legacy_chart_after_failed_projection(self):
        record = generated_record(8)
        stats = {}
        with (patch.object(stock_search,"import_module",side_effect=ImportError("isolating legacy branch")),
              patch("alias_correction.correction",side_effect=np.linalg.LinAlgError("singular"))):
            result = stock_search.fast_yes(*record,diagnostics=stats)
        self.assertTrue(stock.verify(*record,result))
        self.assertEqual(stats["turn_correction_stopped"],"LinAlgError")
        self.assertGreater(stats["charts_tried"],3)


if __name__ == "__main__":
    if sys.argv[1:] == ["--sweep"]:
        for seed in range(1,13):
            record = generated_record(seed)
            begin = perf_counter()
            mode,verified,steps = run_record(record)
            print(seed,record[-1],mode,verified,round(perf_counter()-begin,3),
                  np.rint(steps[0]).tolist() if steps else [],flush=True)
    else:
        unittest.main()
