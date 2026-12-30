"""Attempt to follow a whole ordered polyline without input timestamps.

The default imposes no repetition requirement. Use full_period=True for
the extra condition that a periodic trace covers at least one period.
"""
import argparse
from fractions import Fraction as Q
from functools import reduce
import json
from math import gcd,lcm,ceil
from pathlib import Path
from time import perf_counter

from research.full18.realizability_2026_12_22.engine.problem import (
    Problem, encode, load, number, read_json,
)
from research.full18.realizability_2026_12_22.engine.proof import FIELDS, rational
from . import pathproof, repeat


def _input(points,eps,metric,full_period):
    if metric not in ("euclidean","axis") or type(full_period) is not bool:
        raise ValueError("choose axis or euclidean and a Boolean period flag")
    p = Problem(points,eps)
    if not p.points:
        raise ValueError("need at least one point")
    return p


def periods(x,times):
    """Number of simultaneous motor cycles in the proposed scan."""
    D = lcm(*(q.denominator for q in x[:3]))
    h = reduce(gcd,(int(v*D) for v in x[:3]))
    return None if not h else Q(h,D)*(times[-1]-times[0])


def _exclude(p,metric,full):
    if full:
        evidence = repeat.reject(p.points,p.epsilon,metric=metric)
        if evidence:
            return evidence
    if p.epsilon==0:
        # An analytic path in a finite union of lines lies on one line.
        (x,y),*rest = p.points
        base = next(((a-x,b-y) for a,b in rest if (a,b)!=(x,y)),None)
        if base and any((a-x)*base[1]!=(b-y)*base[0] for a,b in rest):
            return dict(kind="noncollinear_exact_polygon")
    return None


def _proof(p,x,t,metric,full,estimate):
    x = tuple(map(rational,x))
    t = tuple(map(rational,t))
    cycles = periods(x,t)
    if full and cycles is not None and cycles<1:
        return None
    # Ask first for a tighter bound rounded up to a tenth of a micrometre.
    # The estimate can never pass in place of a full directed replay.
    first = min(p.epsilon,Q(ceil(estimate*10000),10000))
    for e in dict.fromkeys([first,p.epsilon]):
        cert = pathproof.certify(x,t,p.points,e,metric=metric)
        if cert:
            return dict(kind="scanner",hardware=dict(zip(FIELDS,map(str,x))),
                        progress_s=list(map(str,t)),proof_budget_mm=str(e),path=cert)
    return None


def solve(points,eps,*,metric="axis",full_period=False):
    p = _input(points,eps,metric,full_period)
    def result(status,certificate):
        return dict(format="wedge-curve-1",problem=p.stamp,metric=metric,
                    full_period=full_period,status=status,certificate=certificate)
    proof = _exclude(p,metric,full_period)
    if proof:
        return result("NO",proof)
    if all(v==p.points[0] for v in p.points) and max(map(abs,p.points[0]))<=5:
        x = [0]*9+[Q(3,2)]*3+[100,5,0,0]+list(p.points[0])
        cert = _proof(p,x,range(len(p.points)),metric,full_period,0)
        if cert:
            return result("YES",cert)
    if len(p.points)<4:
        return result("UNKNOWN",None)
    from . import fit_curve
    from numpy.linalg import LinAlgError
    attempts = ([fit_curve.fit_axes,fit_curve.fit] if metric=="axis" else [fit_curve.fit])
    for proposal in attempts:
        try:
            x,t = proposal(p.points)
            e = fit_curve.sampled_error(x,t,p.points,32,axes=metric=="axis")
            cert = _proof(p,x,t,metric,full_period,e)
            if cert:
                return result("YES",cert)
        except (ValueError,ArithmeticError,RuntimeError,LinAlgError):
            continue
    return result("UNKNOWN",None)


def verify(points,eps,receipt,*,metric="axis",full_period=False):
    try:
        p = _input(points,eps,metric,full_period)
        if (receipt["format"]!="wedge-curve-1" or receipt["problem"]!=p.stamp
                or receipt["metric"]!=metric or receipt["full_period"] is not full_period):
            return False
        c = receipt["certificate"]
        if receipt["status"]=="NO":
            check = _exclude(p,metric,full_period)
            return check is not None and encode(c)==encode(check)
        if receipt["status"]!="YES" or c["kind"]!="scanner":
            return False
        x = tuple(number(c["hardware"][k]) for k in FIELDS)
        times = tuple(map(number,c["progress_s"]))
        cycles = periods(x,times)
        if full_period and cycles is not None and cycles<1:
            return False
        e = number(c["proof_budget_mm"])
        return (0<=e<=p.epsilon and pathproof.verify(x,times,p.points,e,c["path"],metric=metric))
    except (KeyError,TypeError,ValueError,IndexError,ArithmeticError,AttributeError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path,help="ordered x,y CSV or JSON observations in mm")
    ap.add_argument("--epsilon",help="error allowance in mm")
    ap.add_argument("--metric",choices=("axis","euclidean"),default="axis")
    ap.add_argument("--full-period",action="store_true",help="require at least one full period of periodic motion")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("-o","--output",type=Path)
    out.add_argument("--verify",type=Path)
    args = ap.parse_args()
    try:
        p = load(args.input,epsilon=args.epsilon)
        if p.mode!="free" or p.prior!="december" or p.deadline is not None or not p.ordered:
            raise ValueError("expected an untimed ordered December record, no deadline")
        opts=dict(metric=args.metric,full_period=args.full_period)
        if args.verify:
            r = read_json(args.verify)
            good = verify(p.points,p.epsilon,r,**opts)
            print(json.dumps(dict(verified=good,status=r["status"] if good else None)))
            return 0 if good else 1
        import os
        for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            os.environ[key] = "1"
        start = perf_counter()
        r = solve(p.points,p.epsilon,**opts)
        if r["status"]!="UNKNOWN" and not verify(p.points,p.epsilon,r,**opts):
            raise ArithmeticError("receipt failed replay")
        payload=json.dumps(r,indent=2,allow_nan=False)
        if args.output:
            with args.output.open("x",encoding="utf-8") as f:
                f.write(payload+"\n")
            print(json.dumps(dict(status=r["status"],elapsed_s=round(perf_counter()-start,4))))
        else:
            print(payload)
        return 3 if r["status"]=="UNKNOWN" else 0
    except (ValueError,ArithmeticError,TypeError,ImportError,OSError) as exc:
        ap.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
