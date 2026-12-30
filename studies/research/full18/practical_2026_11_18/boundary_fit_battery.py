"""Fixed coupled-vector blind challenge with independently proved feasible bands."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

import numpy as np

from boundary_fit import FEASIBILITY, propose
from blind_fit import TIMES, forward_batch, jacobian
from witness import check

sys.path.insert(0, str(FEASIBILITY.parent/"certificate_engine"))
from engine import certify, MODEL


def fixture(case, times=None):
    rng = Random(20261118 + case)
    def pick(a, b, d):
        return F(rng.randint(a,b),d)
    c = {"d":pick(65,190,1), "g":pick(3,14,1), "tx":pick(-13,13,100),
         "ty":pick(-13,13,100), "bx":pick(-45,45,10), "by":pick(-45,45,10)}
    for j in (1,2,3):
        c[f"v{j}"] = pick(-41,41,100)
        c[f"r{j}"] = pick(-180,180,1000)
        c[f"p{j}"] = pick(-12,12,100)
        c[f"n{j}"] = pick(133,177,100)
    regime = case % 4
    if regime == 1:
        c["v2"] = c["v1"]+F(1,300)
    if regime == 2:
        c["v2"] = c["v1"]
    if regime == 3:
        for j in (1,2,3):
            c[f"v{j}"] /= 80
    chart = {k:str(v) for k,v in c.items()}
    if times is None:
        exact = certify({"model":MODEL, "provenance":"phase 2 coupled synthetic check",
                         "sampling":{"count":200,"step":"1/20","start":"0"}, "bits":128,
                         "box":{k:[v,v] for k,v in chart.items()}})
        assert len(exact["samples"]) == 200 and all("output" in r for r in exact["samples"])
        assert all(F(lo)>0 for row in exact["samples"] for stage in row["stages"]
                   for lo,_ in stage["guards"].values())
        outputs = [row["output"] for row in exact["samples"]]
    else:
        from timed_trace import trace
        hits, _ = trace(times,chart,128)
        outputs = [[(v.lower,v.upper) for v in p] for p in hits]
    eps = F(1,10**5)
    # Saturate all 400 coordinates with independent signs. The display
    # grid contributes at most 0.5e-14, versus 1e-10 left inside the band.
    amplitude = eps-F(1,10**10)
    readings = []
    for row in outputs:
        spot = []
        for lo, hi in row:
            mid = (F(lo)+F(hi))/2
            value = F(round(mid*10**14),10**14) + rng.choice((-1,1))*amplitude
            assert max(abs(F(lo)-value),abs(F(hi)-value)) <= eps
            spot.append(value)
        readings.append(tuple(spot))
    return readings, eps


def irregular_clock():
    return [F(k-32,20)+F(k%7,10000) for k in reversed(range(200))]


def replay_chart(times,pairs,eps,chart):
    if times is None:
        return check(pairs,eps,chart)
    from timed_trace import timed_result
    return timed_result(times,pairs,eps,chart) or {}


def run(case, legacy=False, irregular=False, followup=False):
    if legacy and irregular:
        raise ValueError("the previous fitter requires the ideal clock")
    times = irregular_clock() if irregular else None
    pairs, eps = fixture(case,times)
    start = perf_counter()
    if legacy:
        from solve_workpiece import bounded_solve
        result = bounded_solve(pairs,eps)
        search_time = None
    else:
        candidate = (propose(pairs,eps,allow_slow=followup) if times is None
                     else propose(pairs,eps,times=times,allow_slow=followup))
        search_time = round(perf_counter()-start,3)
        result = replay_chart(times,pairs,eps,candidate) if candidate is not None else {}
    method = "previous" if legacy else "phase_2_followup" if followup else "phase_2"
    evidence = {"case":case, "method":method,
            "status":"YES" if result.get("status")=="YES" else "NO_WITNESS",
            "epsilon":str(eps), "clock":"irregular" if irregular else "k/20",
            "measured_seconds":round(perf_counter()-start,3),
            "search_seconds":search_time,
            "replayed_error_upper":result.get("max_component_error_upper")}
    if evidence["status"] == "YES":
        evidence["chart"] = result["chart"]
    return evidence


def parity():
    x = np.array([-.3, .67, 1.15, .2, -.08, .034, .03, .2, .02, 1.3, 1.6, 1.8,
                  105., 9., .13, -.1, .7, .2])
    rows = np.array([41,0,135,199])
    np.testing.assert_array_equal(forward_batch(x[None,:], times=TIMES[rows]),
                                  forward_batch(x[None,:]).reshape(200,2)[rows].reshape(-1,1))
    small = forward_batch(x+1e-22j*np.eye(18), times=TIMES[rows]).imag/1e-22
    np.testing.assert_array_equal(small, jacobian(x).reshape(200,2,18)[rows].reshape(-1,18))


def replay_file(path):
    saved = json.loads(path.read_text(encoding="utf8"))
    count = 0
    for row in saved:
        if row["status"] == "NO_WITNESS":
            continue
        assert row["status"] == "YES" and row["clock"] in ("irregular","k/20")
        times = irregular_clock() if row["clock"] == "irregular" else None
        pairs, eps = fixture(row["case"],times)
        result = replay_chart(times,pairs,eps,row["chart"])
        assert (str(eps) == row["epsilon"] and result.get("status") == "YES"
                and result["max_component_error_upper"] == row["replayed_error_upper"])
        count += 1
    print(f"Replayed {count} scanner(s) on all 400 coordinates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, action="append")
    parser.add_argument("--previous", action="store_true")
    parser.add_argument("--irregular", action="store_true")
    parser.add_argument("--output", type=Path, help="save all results with exact scanner charts")
    parser.add_argument("--followup", action="store_true", help="include the subsequent slow-record method")
    parser.add_argument("--replay", type=Path, help="verify saved YES charts on reconstructed workpieces")
    args = parser.parse_args()
    parity()
    if args.replay:
        replay_file(args.replay)
        raise SystemExit
    evidence = []
    for i in args.case or [0,1,2,3]:
        result = run(i,args.previous,args.irregular,args.followup)
        evidence.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!="chart"}), flush=True)
    if args.output:
        args.output.write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
