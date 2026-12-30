"""Short-arc tests with interior, partially saturated and correlated bounded errors."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"practical_2026_11_18"))
from timed_trace import timed_result,trace

EPS=Q(1,100000)


def synthetic(kind):
    # The generators are used only here, before passing observations to the solver.
    previous=json.loads((HERE.parent/"practical_2026_11_18/boundary_fit_slow_followup.json").read_text())
    if kind in ("interior","mixed","biased"):
        ref=3 if kind=="interior" else 7
        hardware=next(item["chart"] for item in previous if item["case"]==ref)
    else:
        hardware={"r1":"0.06","r2":"-0.135","r3":"0.09","p1":"-0.06","p2":"0.09","p3":"0.035",
                  "v1":"0.003","v2":"-0.0043","v3":"0.012","n1":"1.39","n2":"1.57","n3":"1.73",
                  "bx":"1","by":"-0.5","tx":"-0.05","ty":"0.07","g":"8","d":"135"}
    times=[Q(k,20) for k in range(200)]
    if kind in ("independent","biased"):
        times=[t+Q((k%5)-2,10000) for k,t in enumerate(times)]
    endpoints,_=trace(times,hardware,128)
    data=[]
    rng=Random({"interior":1443,"mixed":1447,"independent":1581,"biased":1599}[kind])
    for k,row in enumerate(endpoints):
        values=[]
        for a,v in enumerate(row):
            sign=rng.choice((-1,1))
            if kind=="interior":
                offset=Q(rng.randint(-980000,980000),10**6)
            elif kind=="biased":
                # A common, unequal coordinate bias plus bounded jitter correlated in time.
                offset=Q(35 if a==0 else -45,100)+Q((k//13)%4-2,20)+Q(rng.randint(-475,475),1000)
            else:
                offset=sign*(1-Q(1,10**5)) if rng.random()<.22 else Q(rng.randint(-850000,850000),10**6)
            values.append(Q(round(v.midpoint*10**14),10**14)+EPS*offset)
        data.append(tuple(values))
    assert timed_result(times,data,EPS,hardware)["status"]=="YES"
    return times,data


def run(kind,debug=False):
    from mixed_band import propose
    times,data=synthetic(kind)
    start=perf_counter()
    chart=propose(data,EPS,times=times,progress=(lambda *v:print(kind,*v,flush=True)) if debug else None)
    elapsed=perf_counter()-start
    replay=timed_result(times,data,EPS,chart,128) if chart else None
    return {"kind":kind,"epsilon":str(EPS),"seconds":elapsed,"status":replay["status"] if replay else "NO_PROPOSAL",
            "certified_error_upper":replay["max_component_error_upper"] if replay else None,"chart":chart}


def baseline(kind):
    import numpy as np
    from boundary_fit import propose as phase2
    from slow_walls import decode
    times,pairs=synthetic(kind)
    accepted=decode(np.asarray(times,float),np.asarray(pairs,float),float(EPS)) is not None
    start=perf_counter()
    chart=phase2(pairs,EPS,times=times,allow_slow=True)
    replay=timed_result(times,pairs,EPS,chart,128) if chart else None
    return {"kind":kind,"epsilon":str(EPS),"seconds":perf_counter()-start,
            "wall_decoder_accepted":accepted,"status":replay["status"] if replay else "NO_PROPOSAL",
            "certified_error_upper":replay["max_component_error_upper"] if replay else None,"chart":chart}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=("interior","mixed","independent","biased"),action="append")
    parser.add_argument("--debug",action="store_true")
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--replay",type=Path)
    args=parser.parse_args()
    if args.replay:
        if not __debug__:
            raise RuntimeError("point replay requires Python assertions enabled")
        for row in json.loads(args.replay.read_text()):
            times,pairs=synthetic(row["kind"])
            if row["chart"]:
                result=timed_result(times,pairs,EPS,row["chart"],128)
                assert result["status"]=="YES" and result["max_component_error_upper"]==row["certified_error_upper"]
        print("Replayed all stored point certificates.")
    else:
        table=[]
        for k in args.kind or ("interior","mixed","independent","biased"):
            item=baseline(k) if args.baseline else run(k,args.debug)
            table.append(item)
            print(k,item["status"],item["seconds"],float(Q(item["certified_error_upper"])) if item["chart"] else None,flush=True)
        if args.output:
            args.output.write_text(json.dumps(table,indent=2)+"\n",encoding="utf-8")
