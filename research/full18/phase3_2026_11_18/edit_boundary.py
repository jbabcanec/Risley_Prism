"""Certify an interval of one-coordinate edits and an outside point on the ordinary clock."""

import json
from fractions import Fraction as Q
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"practical_2026_11_18"))
from timed_trace import trace
from decide_workpiece import FULL18, read_workpiece, decide, verify_result


def edit_interval(times,pairs,epsilon,chart,index,axis):
    """Closed edits certified by one scanner, leaving every other band in force."""
    hits,guards = trace(times,chart,128)
    if not all(Q(v)>0 for v in guards.values()):
        raise ValueError("positive traversal required")
    for i,(spot,reading) in enumerate(zip(hits,pairs,strict=True)):
        for j,(hit,y) in enumerate(zip(spot,reading,strict=True)):
            if (i,j)!=(index,axis) and max(abs(hit.lower-y),abs(hit.upper-y))>epsilon:
                raise ValueError("scanner cannot certify the fixed observations")
    hit = hits[index][axis]
    y = pairs[index][axis]
    return hit.upper-epsilon-y, hit.lower+epsilon-y


def main():
    times,pairs,eps = read_workpiece(FULL18/"continuation_2026_10_13/roundtrip_demo/scan_input.json")
    chart = json.loads((FULL18/"feasibility_2026_11_18/six_decimal_witness.json").read_text())["chart"]
    lo,hi = edit_interval(times,pairs,eps,chart,97,0)
    assert lo<0<hi
    mutated = list(pairs)
    # A deliberately loose, explicit point outside the bounded physical range.
    mutated[97] = (pairs[97][0]+4_000_000,pairs[97][1])
    proof = decide(times,mutated,eps,fit_seconds=0)
    assert proof["status"]=="NO" and verify_result(times,mutated,eps,proof)
    print("Closed safe edit interval for x[97]",float(lo),float(hi))
    print("Exact endpoints",lo,hi)
    print("Outside comparison at +4,000,000:",proof["certificate"]["kind"])


if __name__=="__main__":
    main()
