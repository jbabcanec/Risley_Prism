"""Recompute and independently replay the four untimed demonstrations."""
from fractions import Fraction as Q
import argparse
import json
from math import isqrt
from pathlib import Path
from . import cap, closed_radial, repeat, scan
from research.full18.realizability_2026_12_22 import engine
from research.full18.realizability_2026_12_22.engine.proof import FIELDS
from research.full18.realizability_2026_12_22.engine.bounds import Rays,arithmetic
from research.full18.realizability_2026_12_22.engine.problem import encode,read_json


def _squared(z,a,b):
    u,v=b[0]-a[0],b[1]-a[1]
    dx,dy=z[0]-a[0],z[1]-a[1]
    h=u*u+v*v
    t=min(1,max(0,(dx*u+dy*v)/h)) if h else 0
    return (dx-t*u)**2+(dy-t*v)**2


def excursion(p,receipt,t):
    """Prove an old exposure-only trajectory misses every polygon edge at t."""
    c=receipt["certificate"]
    if not Q(c["timestamps"][0])<t<Q(c["timestamps"][-1]):
        raise ValueError("time outside scan")
    x=[Q(c["scanner"][k]) for k in FIELDS]
    ctx=arithmetic(96)
    ray=Rays([(v,v) for v in x],"december",ctx)
    xy=ray.trace(ray.orientations(t,t),strict=True)
    z=[Q(v.l+v.h,2*ctx.S) for v in xy]
    uncertainty=sum(Q(v.h-v.l,2*ctx.S) for v in xy)
    d2=min(_squared(z,a,b) for a,b in zip(p.points,p.points[1:]))
    lower=Q(isqrt(d2*10**12//1),10**6)-uncertainty
    return dict(t=str(t),lower_um=int(1000*lower))


def find_excursion(p,r):
    """Sample for a candidate time, then prove a lower bound rationally."""
    import numpy as np
    from research.full18.realizability_2026_12_22.engine.fit import forward
    c=r["certificate"]
    x=[float(Q(c["scanner"][k])) for k in FIELDS]
    times=list(map(Q,c["timestamps"]))
    t=[(a+b)/2 for a,b in zip(times,times[1:])]
    xy=forward(x,t)
    pts=np.asarray(p.points,float)
    a=pts[:-1]
    v=np.diff(pts,axis=0)
    w=xy[:,None,:]-a
    s=np.clip((w*v).sum(axis=2)/np.maximum(1e-20,(v*v).sum(axis=1)),0,1)
    d2=((w-v*s[:,:,None])**2).sum(axis=2).min(axis=1)
    return excursion(p,r,t[np.argmax(d2)])


def thresholds(points,metric):
    lo,hi=0,100000
    while hi-lo>1:
        n=(hi+lo)//2
        if repeat.reject(points,Q(n,10**6),metric=metric):
            lo=n
        else:
            hi=n
    return repeat.reject(points,Q(lo,10**6),metric=metric)


def build(points):
    p=engine.Problem(points,".01",mode="free")
    old=engine.solve(p,seconds=10)
    if old["status"]!="YES":
        raise ValueError("no old witness")
    old.pop("run")
    row=dict(point_only=old,excursion=find_excursion(p,old),
             centered=closed_radial.lower_bound(points),
             turn_bound=cap.bound(points,".01"))
    for metric in ("axis","euclidean"):
        row[metric]=dict(
            upper=scan.solve(points,".1",metric=metric,full_period=True),
            lower=thresholds(points,metric),
            ten_um=scan.solve(points,".01",metric=metric,full_period=True))
    return row


def check(points,row):
    p=engine.Problem(points,".01",mode="free")
    old=row["point_only"]
    if not engine.verify(p,old) or old["status"]!="YES":
        raise ValueError("invalid sampled proof")
    gap=row["excursion"]
    if (excursion(p,old,Q(gap["t"]))!=gap or gap["lower_um"]<=15 or
            encode(closed_radial.lower_bound(points))!=encode(row["centered"]) or
            encode(cap.bound(points,".01"))!=encode(row["turn_bound"])):
        raise ValueError("invalid ancillary calculation")
    for metric in ("axis","euclidean"):
        r=row[metric]
        for key,e,v in (("upper",".1","YES"),("ten_um",".01","NO")):
            if r[key]["status"]!=v or not scan.verify(points,e,r[key],metric=metric,full_period=True):
                raise ValueError("invalid "+metric+" "+key+" proof")
        low=r["lower"]
        if not repeat.verify(points,low["epsilon_mm"],low,metric=metric):
            raise ValueError("invalid repeat proof")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="write a new study instead of checking the stored file")
    a=parser.parse_args()
    if a.output:
        import os
        for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            os.environ[name]="1"
        results={k:build(p) for k,p in closed_radial.archived()}
    else:
        results=read_json(Path(__file__).with_name("receipts.json"))
    for k,p in closed_radial.archived():
        row=results[k]
        check(p,row)
        print(k,len(p),"point-only excursion in um >=",row["excursion"]["lower_um"])
        for metric in ("axis","euclidean"):
            r=row[metric]
            c=r["upper"]["certificate"]
            x=[Q(c["hardware"][name]) for name in FIELDS]
            print(metric,"bounds um",float(1000*Q(r["lower"]["epsilon_mm"])),
                  float(1000*Q(c["path"]["upper_mm"])),
                  "Hz",list(map(float,x[:3])),"duration s",float(Q(c["progress_s"][-1])))
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(results,f,indent=1,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    main()
