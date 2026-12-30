"""Recover a window at exactly the requested tolerance, or give partial bounds.

One common translation. No timing, winding labels, order, assumed beam
center or closing edge. Proof replay of the recovered scanner uses only
the standard library and the project. See README.md for termination scope.
"""
from fractions import Fraction as Q
from hashlib import sha256
from itertools import count
from pathlib import Path
import json
import argparse
from . import extent, hull, solve, translation, verify as window
from research.full18.realizability_2026_12_22.engine.problem import number,encode,read_json


def _setup(points,eps):
    p=translation._cloud(points)
    e=number(eps)
    if not p or e<0:
        raise ValueError("expected a nonempty planar target and nonnegative tolerance")
    signature=sha256(encode([[str(a),str(b)] for a,b in p]).encode()).hexdigest()
    return p,e,dict(format="unordered_window_v1",epsilon_mm=str(e),input_sha256=signature)


def _result(header,lower,no,w):
    n=w["count"] if w else None
    if n is not None and n<lower:
        raise ArithmeticError("conflicting certificates")
    status=("NO" if lower==4 else "UNKNOWN" if w is None else
            "MINIMUM" if lower==n else "FEASIBLE")
    return dict(header,status=status,lower_count=lower if lower<=3 else None,
                upper_count=n,exclusion=no,witness=w)


def _check_upper(p,e,w):
    if type(w["count"])!=int or w["count"] not in (1,2,3):
        return False
    if w["kind"]=="stationary_v1":
        return extent.check_stationary(p,e,w)
    if w["kind"]=="inner_v1":
        q=w["receipt"]
        g=number(q["gap_mm"])
        return (g>0 and e>=g and q["status"]=="YES" and q["count"]==w["count"]
                and solve.verify(p,e-g,g,q["at_most"],q))
    if w["kind"]!="continuous_v1":
        return False
    x=tuple(map(number,w["settings"]))
    a,b=map(number,w["translation_mm"])
    local=[(u-a,v-b) for u,v in p]
    return (len(x)==18 and solve._active(x)==w["count"] and w["status"]=="FEASIBLE"
            and w["upper_mm"]==w["proof"]["upper_mm"]
            and window.verify(local,e,x,w["duration_s"],w["proof"]))


def _check_lower(p,e,no):
    if no is None:
        return 1
    k=no["excludes_through"]
    if type(k)!=int or not 1<=k<=3:
        return 0
    z=no["receipt"]
    if no["kind"]=="extent" and extent.check(p,e,k,z):
        return k+1
    if no["kind"]=="convexity" and k==1 and hull.verify(p,e,z):
        return 2
    if no["kind"]=="disconnected" and k==3 and z is None and not solve._connected(p,e):
        return 4
    if (no["kind"]=="outer" and z["status"]=="NO"
            and solve.verify(p,e,z["gap_mm"],k,z)):
        return k+1
    return 0


def verify(points,eps,d):
    """Only accept a checked positive statement, exclusion, or both."""
    try:
        p,e,h=_setup(points,eps)
        w,no=d["witness"],d["exclusion"]
        if w is None and no is None:
            return False
        if w is not None and not _check_upper(p,e,w):
            return False
        k=_check_lower(p,e,no)
        return k>0 and encode(d)==encode(_result(h,k,no,w))
    except (KeyError,TypeError,ValueError,IndexError,AttributeError,ArithmeticError):
        return False


def _obstructions(p,e):
    if not solve._connected(p,e):
        return 4,dict(kind="disconnected",excludes_through=3,receipt=None)
    for k in (3,2,1):
        z=extent.exclude(p,e,k)
        if z:
            return k+1,dict(kind="extent",excludes_through=k,receipt=z)
    z=hull.exclude(p,e)
    if z:
        return 2,dict(kind="convexity",excludes_through=1,receipt=z)
    return 1,None


def _refine(p,e,h,lo,no,w,rounds):
    # A fair diagonal schedule. Each fixed positive gap is retried at
    # unbounded budget. A single shrinking gap with a growing budget
    # would have no such guarantee.
    for r in (count() if rounds is None else range(rounds)):
        for j in range(r+1):
            gap=e/2**(j+1)
            for k in range(lo,(w["count"] if w else 4)):
                if k<lo or (w and k>=w["count"]):
                    continue
                for outside in (True,False):
                    q=solve.decide(p,e if outside else e-gap,gap,k,budget=8<<(r-j))
                    if outside and q["status"]=="NO":
                        no=dict(kind="outer",excludes_through=k,receipt=q)
                        lo=k+1
                        break
                    if not outside and q["status"]=="YES":
                        w=dict(kind="inner_v1",count=q["count"],receipt=q)
                        break
                if lo==4 or (w and lo==w["count"]):
                    return _result(h,lo,no,w)
    return _result(h,lo,no,w)


def recover(points,eps,*,discover=True,rounds=0,cap=8,width=2):
    """Return exact-tolerance evidence. None rounds means unrestricted work.

    By default use direct geometric certificates and constructive discovery.
    Bounded work can be inconclusive. For positive eps the unbounded diagonal
    stops if eps avoids all three infima. At a threshold it may run forever.
    """
    if rounds is not None and (type(rounds)!=int or rounds<0):
        raise ValueError("expected nonnegative refinement rounds or None")
    p,e,h=_setup(points,eps)
    lo,no=_obstructions(p,e)
    if lo==4:
        return _result(h,lo,no,None)
    if lo==1:
        static=extent.stationary(p,e)
        if static:
            return _result(h,lo,None,static)
    w=None
    if discover:
        from . import propose
        try:
            candidate=propose.recover(p,e,cap=cap,width=width)
        except (ArithmeticError,ValueError,RuntimeError):
            # Numerical discovery does not participate in completeness.
            candidate={"status":"UNKNOWN"}
        if candidate["status"]=="FEASIBLE":
            w=dict(candidate,kind="continuous_v1")
            if not _check_upper(p,e,w):
                raise ArithmeticError("candidate proof failed")
            if w["count"]==lo:
                return _result(h,lo,no,w)
    if not e:
        raise ArithmeticError("zero-tolerance disjunction was not resolved")
    return _refine(p,e,h,lo,no,w,rounds)


def input_data(path,epsilon,scale=None,threshold=None):
    if path.suffix.lower()==".json":
        if epsilon is None:
            raise ValueError("set --eps in mm on JSON input")
        return read_json(path,decimal=True),number(epsilon),None
    from research.full18.blind_shape_2026_12_22.recover import image_points
    p,m=image_points(path,mm_per_pixel=scale,threshold=threshold)
    e=number(epsilon) if epsilon is not None else 3*number(m["mm_per_pixel"])
    return p,e,m


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("--eps",help="maximum whole-path error in mm, default 3 pixels for pictures")
    ap.add_argument("--mm-per-pixel",help="picture scale, default normalized radius of 6 mm")
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--rounds",type=int,default=0,help="additional rounds of exact-tolerance refinement")
    ap.add_argument("--unbounded",action="store_true",help="may run forever at a critical tolerance")
    ap.add_argument("--no-discovery",action="store_true")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--verify",type=Path)
    a=ap.parse_args()
    p,e,meta=input_data(a.path,a.eps,a.mm_per_pixel,a.threshold)
    if a.verify:
        out=read_json(a.verify)
        if out.get("image")!=meta or not verify(p,e,out["result"]):
            raise SystemExit("No valid nonempty evidence for this input.")
        print("Verified",out["result"]["status"])
        return
    d=recover(p,e,discover=not a.no_discovery,rounds=None if a.unbounded else a.rounds)
    if (d["witness"] or d["exclusion"]) and not verify(p,e,d):
        raise ArithmeticError("receipt failed replay")
    out=json.dumps(dict(result=d,image=meta),indent=2)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:
            f.write(out+"\n")
        print({k:d[k] for k in ("status","epsilon_mm","lower_count","upper_count")})
    else:
        print(out)


if __name__=="__main__":
    main()
