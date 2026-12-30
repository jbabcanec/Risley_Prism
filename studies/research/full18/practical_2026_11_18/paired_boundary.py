"""Generate and challenge a 200-row moving scan with a bracketed global optimum."""

import json
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

from timed_trace import trace
from decide_workpiece import practical_result, verify_result


def record():
    # Generation only. The decision takes just the recorded times, positions
    # and epsilon. All three wedges rotate, with nonzero source and launch.
    chart = dict(v1="1/7",v2="-1/10",v3="1/16",r1="1/30",r2="-1/46",r3="1/91",
                 p1="1/15",p2="-1/20",p3="1/35",n1="31/20",n2="81/50",n3="143/100",
                 g="7",d="110",tx="1/500",ty="-3/1000",bx="1/2",by="-1/4")
    anchor = tuple(Q(k,10) for k in range(100))
    hits,_ = trace(anchor,chart,128)
    times, pairs = [], []
    eta = Q(1,1000)
    for k,(t,spot) in enumerate(zip(anchor,hits)):
        mid = tuple(Q(round(c.midpoint*10**16),10**16) for c in spot)
        sign = 1 if k % 3 else -1
        times.extend([t,t+Q(1,10**20)])
        pairs.extend([(mid[0]-eta,mid[1]+sign*eta),(mid[0]+eta,mid[1]-sign*eta)])
    return tuple(times),tuple(pairs),eta


def check(output=None):
    times,pairs,eta = record()
    results = {}
    for name,eps in (("below",eta-Q(2,10**13)),("above",eta+Q(1,10**12))):
        start = perf_counter()
        decision = practical_result(times,pairs,eps,fit_seconds=60,phase3=False)
        elapsed = perf_counter()-start
        assert decision and decision["status"] == ("YES" if name == "above" else "NO")
        assert verify_result(times,pairs,eps,decision)
        results[name] = {"decision":decision,"decision_seconds":round(elapsed,4)}
    results["global_optimum_bracket"] = bracket(pairs,eta,results)
    if output:
        Path(output).write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    return results


def bracket(pairs, eta, results):
    # Any scanner with error <= eta satisfies the endpoint radius hypotheses
    # on the actual rows used for the motion certificate.
    proof = results["below"]["decision"]["certificate"]
    assert proof["kind"] == "short_time_motion"
    i,j = proof["rows"]
    assert all(sum((abs(x)+eta)**2 for x in pairs[k]) <= 81 for k in (i,j))
    span = max(abs(a-b) for a,b in zip(pairs[i],pairs[j]))
    lower = min(eta,(span-Q(proof["motion_upper"]))/2)
    upper = Q(results["above"]["decision"]["max_component_error_upper"])
    assert lower <= upper
    return {"lower":str(lower),"upper":str(upper),"width":str(upper-lower)}


def replay(path):
    times,pairs,eta = record()
    results = json.loads(path.read_text(encoding="utf8"))
    for key,status,epsilon in (("below","NO",eta-Q(2,10**13)),("above","YES",eta+Q(1,10**12))):
        decision = results[key]["decision"]
        assert decision["status"] == status and verify_result(times,pairs,epsilon,decision)
    assert results["global_optimum_bracket"] == bracket(pairs,eta,results)
    return results


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(description=__doc__)
    mode = args.add_mutually_exclusive_group()
    mode.add_argument("--output",type=Path)
    mode.add_argument("--replay",type=Path)
    options = args.parse_args()
    data = replay(options.replay) if options.replay else check(options.output)
    for key in ("below","above"):
        item = data[key]
        print(key,item["decision"]["status"],item["decision"]["epsilon"],item["decision_seconds"])
    print("Global optimum bracket width", float(Q(data["global_optimum_bracket"]["width"])))
