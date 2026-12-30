"""Replay full-prior separating probes, physical positive controls and clock rounding."""

from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
from time import perf_counter

import spectral_support as spectral
from timed_trace import timed_result, trace
from decide_workpiece import CLOCK20, FULL18, decide, practical_result, read_workpiece, verify_result
from clock_check import rational_trace
from optical_graph import NATIVE
from oscillation import oscillation_no
from oscillation_checks import rotating_scan

HERE = Path(__file__).resolve().parent


def chirped_record():
    directions = ((1,1),(-1,1),(-1,-1),(1,-1))
    return tuple(tuple(Q(100*u) for u in directions[round(4*(Q(8,25)*k+Q(k*k,10000))) % 4])
                 for k in range(200))


def check(write=False):
    data = chirped_record()
    eps = Q(10)
    # Every reported position has an actual independent single-spot scanner.
    for y in set(data):
        assert decide([0],[y],0)["status"] == "YES"
    assert oscillation_no(CLOCK20,data,eps) is None
    start = perf_counter()
    result = decide(CLOCK20,data,eps,fit_seconds=0,exact_seconds=0)
    elapsed = perf_counter()-start
    assert result["status"] == "NO" and result["certificate"]["kind"] == "modulated_rotor_support_v1"
    assert verify_result(CLOCK20,data,eps,result)
    p = result["certificate"]
    if write:
        workpiece = {"model":result["model"], "timestamps":[str(t) for t in CLOCK20],
                     "observations":[[int(x),int(y)] for x,y in data],"epsilon":str(eps)}
        for name,body in (("chirped_workpiece",workpiece),("chirped_no",result)):
            (HERE/(name+".json")).write_text(json.dumps(body,separators=(",",":"))+"\n",encoding="utf8")
    wrong = deepcopy(result)
    wrong["certificate"]["rows"][0][1] += 1
    assert not verify_result(CLOCK20,data,eps,wrong)
    times = tuple(t+Q((-1)**i,10007) for i,t in enumerate(CLOCK20))
    found = spectral.find(times,data,eps)
    assert found and spectral.checked(times,data,eps,found["rows"],found["frequency_grid"],found["phase_grid"]) == found
    # Stress arbitrary order, absolute time origin, and a perturbation smaller
    # than the precision of a native float clock.
    late = tuple(Q(10**90)+t+Q(1,10**90) for t in reversed(times))
    assert spectral.find(late,data[::-1],eps)
    assert not spectral.find(CLOCK20,rotating_scan(100,Q(1,3)),Q(0))
    high = ((100,0),(0,100),(-100,0),(0,-100))*50
    assert not oscillation_no(CLOCK20,high,Q(1))
    assert spectral.find(CLOCK20,high,Q(1))
    print(f"Aperiodic full-prior NO at {eps}, {len(p['rows'])} supporting rows, {elapsed:.3f} s.")
    print("Irregular and shifted clocks passed; feasible moving scan and corrupted NO receipt rejected as NO proofs.")

    for denominator,times in ((20,[Q(-1,10),0,Q(1,20)]),(60,[Q(-1,3),Q(1,4),Q(1,5)]),
                              (80,[Q(3,80),Q(-1,16),0,Q(1,5),Q(3,80)])):
        times = tuple(map(Q,times))
        pairs,values = rational_trace(times,denominator)
        chart = {k:str(values[k]) for k in NATIVE}
        for bits in (80,128,192):
            hits,guards = trace(times,chart,bits)
            assert all(Q(v)>0 for v in guards.values())
            assert all(v.lower<=y<=v.upper for hit,row in zip(hits,pairs) for v,y in zip(hit,row))
        assert timed_result(times,pairs,Q(1,10**18),chart)
        reject = list(pairs)
        reject[0] = (pairs[0][0]+Q(1,10**15),pairs[0][1])
        assert timed_result(times,reject,Q(1,10**18),chart) is None
    print("Dyadic verifier enclosed exact moving-ray hits at three precisions on three clocks.")


def localized_edits(write=False):
    times,pairs,eps = read_workpiece(FULL18/"continuation_2026_10_13/roundtrip_demo/scan_input.json")
    altered = list(pairs)
    x,y = altered[97]
    altered[97] = x+Q("0.00003"),y
    results = {}
    for name,data,allowance in (("archived_tighter",pairs,Q("0.00000048")),
                                ("single_spot_edit",tuple(altered),eps)):
        start = perf_counter()
        receipt = practical_result(times,data,allowance,15,phase3=False)
        result = {"seconds":round(perf_counter()-start,4), "epsilon":str(allowance),"fit_budget_seconds":15,
                  "status":receipt["status"] if receipt else "no Phase 2 certificate within budget"}
        if receipt:
            assert verify_result(times,data,allowance,receipt)
            result["receipt"] = receipt
        results[name] = result
        print(name,result["status"],result["seconds"])
    if write:
        (HERE/"localized_edit_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="write the canonical aperiodic example and NO receipt")
    parser.add_argument("--localized-edits",action="store_true",help="benchmark two subtle original-clock changes")
    args = parser.parse_args()
    if args.localized_edits:
        localized_edits(args.write)
    else:
        check(args.write)
