"""Blind public-solver controls for clock dilation and approach to band contact."""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from random import Random
from time import perf_counter

from phase_lift_checks import cases,pattern
import stock
import stock_search
from full_phase_checks import blind_record


def attempt(times,pairs,eps):
    diagnostics = {}
    start = perf_counter()
    receipt = stock_search.fast_yes(times,pairs,eps,"triple",diagnostics=diagnostics)
    seconds = round(perf_counter()-start,3)
    if receipt:
        assert stock.verify(times,pairs,eps,"triple",receipt)
    return {"found":bool(receipt),"seconds_to_result":seconds,"search":diagnostics}


def run(irregular):
    path = Path(stock.__file__).with_name("sparse_clock_workpiece.json")
    record = stock.public.read_workpiece(path,extra_models=(stock.MODEL,))
    saved = attempt(*record)
    assert saved["found"]
    print("saved sparse workpiece",saved,flush=True)
    receipt = json.loads(Path(__file__).with_name("recovered_sparse.json").read_text(encoding="utf-8"))
    times,points,eps = record
    assert stock.verify(times,points,eps,"triple",receipt)
    shifted = [t-Q(receipt.get("phase_origin_s",0)) for t in times]
    chart = {k:Q(v) for k,v in receipt["chart_exact"].items()}
    trace,_ = stock.timed_trace.trace_rays(shifted,chart,160)
    error = max(max(abs(z.lower-v),abs(z.upper-v)) for point,goal in zip(trace,points,strict=True)
                for z,v in zip(point,goal,strict=True))
    print("saved scanner coordinate error upper bound in mm",Q((error*10**12).__ceil__(),10**12))
    # Holding the hardware and timestamps fixed isolates the effect of precision.
    for exponent in (8,16,32):
        record = blind_record("triple","separate",Q(1,10**exponent),dilation=3000)
        result = attempt(*record)
        print(f"effective halfwidth 1e-{exponent} mm",result,flush=True)
        assert result["found"]
    if irregular:
        chart = next(s[2] for s in cases() if s[1]=="triple")
        rng = Random(19019)
        offsets = [Q(109*rng.randrange(-10000,10001),100003+2*i) for i in range(47)]
        eps = Q(1,100)
        for dilation in (1,10,1000):
            # Here both the nominal separation AND the jitter grow together.
            clock = [Q(13,11)+dilation*(70*i+u) for i,u in enumerate(offsets)]
            times,pairs = pattern(chart,clock,eps,Q(1,1000))
            source = stock.stock_result(times,pairs,eps,chart,"triple")
            assert source and stock.verify(times,pairs,eps,"triple",source)
            result = attempt(times,pairs,eps)
            print(f"irregular clock dilation {dilation}, span {float(clock[-1]-clock[0]):.1f} s",result,
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--irregular",action="store_true")
    run(parser.parse_args().irregular)
