"""Deterministic structural timings. No fitting to a collection of scans."""
import argparse
from fractions import Fraction as Q
import json
import os
import platform
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",action="store_true",help="also time the older disk builder once")
    parser.add_argument("--repeats",type=int,default=3)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name] = "1"
    import numpy as np
    import scipy

    from . import Problem, solve, verify
    from .fit import forward
    from .test_fast_disk import pattern
    from ..disk import build

    x = np.array([1.12,-.45,2.09,.125,.098,.061,.02,-.035,.044,
                  1.47,1.51,1.40,117.,7.,.014,-.011,1.,-.3])
    t = np.arange(200)/20
    y = forward(x,t)
    points = .999*pattern(200)
    free = Problem(points,".01")
    jobs = [
        ("timed",Problem(y,".01",times=t),{}),
        ("timed_october",Problem(y,".01",times=t,prior="october"),{}),
        ("unknown_step",Problem(y,".01",mode="grid",deadline="9.95"),{}),
        ("latent_jitter",Problem(forward(x,t+.0005*np.sin(t*8)),".01",deadline="9.95"),{}),
        ("free",free,{}),
        ("free_2000",Problem(.999*pattern(2000),".01"),{}),
        ("outside_disk",Problem(1.6*points,".01"),{}),
        ("wide_rational",Problem(1.6*points,".01"),{"numeric":False,"construct":True}),
        ("impossible_order",Problem(points,".01",deadline=".1"),{}),
        ("cover",Problem([(197,0),(-197,0)],".01"),{"numeric":False}),
        ("budget",Problem([(8,9)],0,deadline=0),{"numeric":False,"boxes":2}),
    ]
    data = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                machine=platform.processor(),threads=1,repeats=args.repeats,results=[])
    for name,p,kwargs in jobs:
        timings = []
        for i in range(args.repeats+1):
            start = perf_counter()
            r = solve(p,seconds=10,**kwargs)
            split = perf_counter()
            ok = verify(p,json.loads(json.dumps(r)))
            end = perf_counter()
            if ok != (r["status"]!="UNKNOWN"):
                raise ArithmeticError(name+" proof discrepancy")
            if i:
                timings.append([1000*(split-start),1000*r["run"]["replay_s"],1000*(end-split)])
        cert = r["certificate"] or {}
        record = dict(name=name,rows=len(p.points),input=p.stamp,status=r["status"],
                      stage=r["run"]["stage"],verified=ok,
                      raw_ms=[[round(v,3) for v in row] for row in timings],
                      median_solve_ms=round(median(a for a,b,c in timings),3))
        if "timestamps" in cert:
            schedule = list(map(Q,cert["timestamps"]))
            record.update(max_error_upper_um=float(1000*Q(cert["max_error_upper_mm"])),
                          last_exposure_s=float(max(schedule)))
        else:
            record.update(reason=cert.get("kind"),cover=r["run"].get("cover"))
        data["results"].append(record)
    if args.baseline:
        # Same rows, same Euclidean requirement as the reference.
        # A stricter 7 µm coordinate solve implies <10 µm Euclidean.
        tighter = Problem(free.points,".007")
        matched = []
        for _ in range(args.repeats):
            start = perf_counter()
            r = solve(tighter,seconds=10)
            elapsed = 1000*(perf_counter()-start)
            if (not verify(tighter,r) or r["status"]!="YES" or
                    2*Q(r["certificate"]["max_error_upper_mm"])**2>free.epsilon**2):
                raise ArithmeticError("unverified Euclidean comparison")
            matched.append(round(elapsed,3))
        data["matched"] = dict(input=free.stamp,subproblem=tighter.stamp,ms=matched,
                               median_ms=median(matched),last_exposure_s=float(
                                   max(map(Q,r["certificate"]["timestamps"]))))
        start = perf_counter()
        program = build(free.points,free.epsilon)
        data["reference"] = dict(input=free.stamp,ms=round((perf_counter()-start)*1000,3),
                                 last_exposure_s=float(program.times[-1]))
    print(json.dumps(data,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
