"""Paired runs for the regular-clock decision engine, no additional margin.

Run from the Wedge root as a module. Timings include proof replay after a
JSON round trip. The independent scanner generating the synthetic observations
is never provided to the solve routine. Optional files are created exclusively.
"""
import argparse
import csv
from fractions import Fraction as Q
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from ..engine import Problem, solve, verify


def suite():
    import numpy as np
    from ..engine.fit import forward

    def make(x,n=200,hz=20,noise=None,eps=".01"):
        times = [Q(i,hz) for i in range(n)]
        y = forward(x,times)
        if noise is not None:
            y += noise
        return Problem(y,eps,times=times)

    x = [1.12,-.45,2.09,.125,.098,.061,.02,-.035,.044,
         1.47,1.51,1.40,117.,7.,.014,-.011,1.,-.3]
    yield "clean",make(x),3
    yield "noisy",make(x,noise=np.random.default_rng(42).uniform(-.0099,.0099,(200,2))),3
    yield "dense_1ms",make(x,n=1001,hz=1000000,eps=".0095"),3
    yield "nine_exact",make(x,n=9,eps=0),3
    v,w = Q(164),Q(0)
    orbit = []
    for i in range(200):
        orbit.append((v,w))
        v,w = (3*v-4*w)/5,(4*v+3*w)/5
    yield "circle_exact",Problem(orbit,0,times=[Q(i,20) for i in range(200)]),3
    yield "opposed",Problem([[197,0],[-197,0]],".01",times=[0,1]),3
    yield "step",Problem([[120,0],[-120,0]],".01",times=[0,".05"]),3
    yield "triangle",Problem([[185,0],[-95,163],[-95,-163]],".01",times=[0,1,2]),3
    yield "tied",Problem([(6,8),(0,10)],3,times=[0,0]),1
    yield "tighter",Problem([(6,8),(0,10)],3-Q(1,10**40),times=[0,0]),1
    # Regression set. No speed sorting or separation filter. The last
    # two records impose a collision and a nearly coincident speed.
    rng = np.random.default_rng(20261222)
    for i in range(12):
        r = rng.uniform
        z = np.r_[r(-3.49,3.49,3),r(.04,.19,3),r(-.5,.5,3),
                  r(1.30,1.54,3),r(60,190),r(6,12),r(-.022,.022,2),r(-2,2,2)]
        if i>=10:
            z[1] = z[0]+(.0001 if i==11 else 0)
        yield "mixed_%02d"%i,make(z,noise=r(-.009,.009,(200,2))),1
    # Apply the archived protocol, retaining the original acquisition order.
    base = Path(__file__).resolve().parents[2]/"guarantee_2026_11_30"/"real_scans"
    for label,n in (("limacon_1_2",144),("trifolium_1_m2",144),
                    ("rose_1_m10",720),("rose_1_10",719)):
        with (base/("thorlabs_fig10_"+label+".csv")).open(encoding="utf-8-sig") as f:
            spots = [(row["x_mm"],row["y_mm"]) for row in csv.DictReader(f)][16:n]
        assert len(spots)==n-16
        for eps in (".01",".1"):
            yield label+"_"+eps,Problem(spots,eps,times=[Q(i*2,5) for i in range(len(spots))]),1


def run(p,classic,seconds):
    t0 = perf_counter()
    r = solve(p,seconds=seconds,classic=classic)
    t1 = perf_counter()
    good = verify(p,json.loads(json.dumps(r)))
    t2 = perf_counter()
    if good != (r["status"] in ("YES","NO")):
        raise AssertionError("receipt failed verification")
    c = r.get("certificate") or {}
    return dict(status=r["status"],stage=r["run"]["stage"],verified=good,
                search_ms=round((t1-t0)*1000,3),total_ms=round((t2-t0)*1000,3),
                max_error_mm=c.get("max_error_upper_mm")),r


def main():
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[k] = "1"
    import numpy as np
    import scipy
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seconds",type=float,default=1.)
    cli.add_argument("--results",type=Path)
    cli.add_argument("--examples",type=Path)
    args = cli.parse_args()
    data = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                machine=platform.processor(),threads=1,budget_seconds=args.seconds,records=[])
    engine = Path(__file__).resolve().parents[1]/"engine"
    data["code_sha256"] = {f.name:sha256(f.read_bytes()).hexdigest()
                           for f in [Path(__file__),*sorted(engine.glob("*.py"))]
                           if not f.name.startswith("test_")}
    # Warm imports once on the clean workload, with no measurement or
    # class-specific optimizer settings carried into a subsequent search.
    records = list(suite())
    for old in (True,False):
        run(records[0][1],old,3.)
    for i,(name,p,repeats) in enumerate(records):
        entry = dict(name=name,rows=len(p.points),epsilon=str(p.epsilon),
                     problem_sha256=p.stamp,classic=[],split=[])
        for k in range(repeats):
            for old in ((True,False) if (i+k)%2==0 else (False,True)):
                m,r = run(p,old,args.seconds)
                entry["classic" if old else "split"].append(m)
                if args.examples and not old and k==0 and m["verified"] and name in (
                        "nine_exact","noisy","step","limacon_1_2_.1"):
                    tag = name.replace("_.1","")
                    obj = dict(observations=[list(map(str,xy)) for xy in p.points],
                               timestamps=list(map(str,p.slots)),epsilon=str(p.epsilon))
                    for suffix,value in ((".json",obj),("_receipt.json",r)):
                        with (args.examples/(tag+suffix)).open("x",encoding="utf-8") as f:
                            json.dump(value,f,indent=2,allow_nan=False)
                            f.write("\n")
        print(name,*(("/".join(dict.fromkeys(m["status"] for m in entry[which])),
                      round(median(m["total_ms"] for m in entry[which]),2))
                     for which in ("classic","split")),flush=True)
        data["records"].append(entry)
    if args.results:
        with args.results.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    main()
