"""Reproduce the short-arc development records and replay their rational charts."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from slow_arc import HERE, propose
from slow_walls import best_signs, stencil
from boundary_fit_battery import fixture, irregular_clock
from timed_trace import timed_result


def test_decoder():
    rng = np.random.default_rng(90318)
    times = np.cumsum(rng.uniform(.6,1.4,10))
    wall = rng.choice((-1,1),len(times))
    data = 3+.015*times-.003*times**2+.7*wall+rng.normal(size=len(times))*.07
    width = 4
    def cost(signs):
        residual = data-.7*np.array(signs)
        return sum((stencil(t)@residual[i:i+width])**2
                   for i in range(len(times)-width+1) for t in (times[i:i+width],))
    exhaustive = min(cost(v) for v in product((-1,1),repeat=len(times)))
    dp = cost(best_signs(times,data,.7,width))
    assert abs(dp-exhaustive)<1e-11
    return {"width":width,"rows":len(times),"enumerated":2**len(times),
            "dynamic_cost":dp,"enumerated_minimum":exhaustive}


def run(case,irregular):
    times = irregular_clock() if irregular else [Fraction(i,20) for i in range(200)]
    pairs,eps = fixture(case,times if irregular else None)
    stages = []
    start = perf_counter()
    candidate = propose(pairs,eps,times=times,progress=lambda stage,details:stages.append(
                        {"stage":stage,**details}))
    solve_seconds = perf_counter()-start
    receipt = timed_result(times,pairs,eps,candidate) if candidate else None
    return {"case":case,"clock":"reordered_irregular" if irregular else "uniform",
            "epsilon":str(eps),"rows":len(times),"solve_seconds":solve_seconds,
            "replay_seconds":perf_counter()-start-solve_seconds,"stages":stages,
            "result":receipt or {"status":"UNRESOLVED"}}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases",nargs="*",type=int,default=[11,15,3,7])
    parser.add_argument("--irregular",action="store_true")
    parser.add_argument("--name",default="slow_results.json")
    args = parser.parse_args()
    output = {"decoder_check":test_decoder(),"cases":[]}
    path = HERE/Path(args.name).name
    for number in args.cases:
        record = run(number,args.irregular)
        output["cases"].append(record)
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
        print(number,record["result"]["status"],round(record["solve_seconds"],2),flush=True)
