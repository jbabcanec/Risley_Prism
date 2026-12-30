"""Bounded-work or exhaustive gap decision for unordered calibrated images.

No motor rates, time values, phase labels, center, beam alignment or
closed-cycle premise are given. See theory.md for the termination argument.
"""
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
from collections import deque
import argparse, json
from pathlib import Path

from . import arc, registered, translation, hull
from .verify import _box_error
from research.full18.realizability_2026_12_22.engine.bounds import (
    Impossible, Rays, Wide, arithmetic, domain, in_prior,
)
from research.full18.realizability_2026_12_22.engine.problem import encode, number, read_json

VERSION="free_window_gap_v1"


def _connected(p,e):
    """The radius-e disk union must be connected. Use exact square cells."""
    if e==0:
        return len(p)==1
    bins={}
    for point in p:
        x,y=point
        bins.setdefault((x//e,y//e),[]).append(point)
    todo=[next(iter(bins))]
    reached=set(todo)
    while todo:
        a,b=todo.pop()
        for i in range(a-2,a+3):
            for j in range(b-2,b+3):
                if (i,j) in reached or (i,j) not in bins:
                    continue
                if any((x-u)**2+(y-v)**2<=4*e**2
                       for x,y in bins[a,b] for u,v in bins[i,j]):
                    reached.add((i,j))
                    todo.append((i,j))
    return len(reached)==len(bins)


def _setup(points,eps,eta,k,turn_limit):
    p=translation._cloud(points)
    e,g=number(eps),number(eta)
    if not p or e<0 or g<=0 or type(k)!=int or k not in (1,2,3):
        raise ValueError("require a nonempty target, e>=0, eta>0 and k in 1..3")
    rho=min(Q(1,100),g/80000)
    W=arc.bound(k,rho/7) if turn_limit is None else number(turn_limit)
    if W<0:
        raise ValueError("turn limit must be nonnegative")
    header=dict(format=VERSION,input_sha256=sha256(encode([[str(x),str(y)] for x,y in p]).encode()).hexdigest(),
                epsilon_mm=str(e),gap_mm=str(g),at_most=k,free_turns=turn_limit is None,
                search_turn_limit=str(W))
    return p,e,g,rho,W,header


def _roots(k,W):
    raw=list(domain("december",arithmetic(80)))
    # Parameter slots 0..2 are total turns over progress in [0,1].
    for slots in combinations(range(3),k):
        box=raw.copy()
        for i in range(3):
            if i in slots:
                box[i]=(-W,W)
            else:
                box[i]=box[3+i]=box[6+i]=(Q(0),Q(0))
                # Retain all possible flat glass plates and both gaps.
        yield tuple(box)


def _clip(box,ctx):
    d=domain("december",ctx)
    out=box[:3]+tuple((max(a,c),min(b,f)) for (a,b),(c,f) in zip(box[3:],d[3:]))
    if any(a>b for a,b in out):
        raise Impossible
    return out


def _outer(box,ctx,n,p,E,pair_cap):
    """All valid images in a box lie within r of ONE common rational net."""
    ray=Rays(box,"december",ctx)
    net=set()
    r=Q(0)
    for i in range(n):
        try:
            z=ray.trace(ray.orientations(Q(i,n),Q(i+1,n)))
        except Wide:
            return "KEEP"
        c=tuple((a.l+a.h)//2 for a in z)
        net.add(tuple(Q(v,ctx.S) for v in c))
        r=max(r,Q(_box_error(z,c),ctx.S))
    # Avoid building an incidence array when one translated ball covers
    # the two clouds by their boxes alone. A failed shortcut never rejects.
    def extent(cloud):
        return sum(max(v)-min(v) for v in zip(*cloud))
    if extent(net)+extent(p)<=2*(E+r):
        return "KEEP"
    result=translation.decide(net,p,E+r,max_pairs=pair_cap)
    return "NO" if result["status"]=="NO" else "KEEP"


def _candidate(box,ctx,rho):
    x=[(a+b)/2 for a,b in box]
    T=max(Q(1),2*max(map(abs,x[:3]))/7)
    x[:3]=[v/T for v in x[:3]]
    # Uniform inward perturbation also repairs a weak travel limit.
    for i,lam in enumerate((5,32,50),3):
        x[i]=min(x[i],Q(ctx.rad.l,ctx.S))*(1-lam*rho)
    b=Q(ctx.beam["december"].l,ctx.S)
    for i in (14,15):
        x[i]=min(b,max(-b,x[i]))
    if not in_prior(x,"december",ctx):
        raise ArithmeticError("bad interior point")
    return x,T


def _active(x):
    return sum(x[j+3]>0 and x[j+9]>1 for j in range(3))


def _split(box,i):
    a,b=box[i]
    m=(a+b)/2
    return (box[:i]+(pair,)+box[i+1:] for pair in ((a,m),(m,b)))


def decide(points,eps,eta,at_most=3,*,turn_limit=None,budget=128):
    """YES at eps+eta, NO at eps. With finite work UNKNOWN is possible.

    budget bounds parameter boxes and limits the cost of inner searches.
    None removes those limits. turn_limit=None covers arbitrary finite
    advances, whereas a numeric value restricts each motor's absolute turns.
    """
    if budget is not None and (type(budget)!=int or budget<0):
        raise ValueError("budget must be a nonnegative integer or None")
    p,e,g,rho,W,header=_setup(points,eps,eta,at_most,turn_limit)
    if not _connected(p,e):
        return dict(header,status="NO",reason="disconnected",visited=0)
    if at_most==1:
        proof=hull.exclude(p,e)
        if proof:
            return dict(header,status="NO",reason="convexity",proof=proof,visited=0)
    E=e+g/4 if turn_limit is None else e
    frontier=deque()
    for box in _roots(at_most,W):
        varying=tuple(i for i,(a,b) in enumerate(box) if a<b)
        frontier.append((box,varying,0))
    visited=0
    pairs=None if budget is None else budget*16
    while frontier:
        if budget is not None and visited>=budget:
            return dict(header,status="UNKNOWN",visited=visited,unresolved=len(frontier))
        box,indices,depth=frontier.popleft()
        level,j=divmod(depth,len(indices))
        ctx=arithmetic(80+level)
        visited+=1
        try:
            box=_clip(box,ctx)
            if _outer(box,ctx,1<<level,p,E,pairs)=="NO":
                continue
        except Impossible:
            continue
        x,T=_candidate(box,ctx,rho)
        # Always limit each trial, even in exhaustive mode. Some midpoints
        # may just touch a physical boundary. Trial limits grow unboundedly.
        nodes=32<<level
        q=registered.decide(p,e+g/2,x,T,g/2,max_nodes=nodes,
                            max_depth=nodes,max_pairs=pairs)
        if q["status"]=="YES":
            return dict(header,status="YES",visited=visited,
                        count=_active(x),settings=list(map(str,x)),duration_s=str(T),
                        translation_mm=q["translation_mm"],upper_mm=q["upper_mm"],proof=q)
        for child in _split(box,indices[j]):
            frontier.append((child,indices,depth+1))
    return dict(header,status="NO",reason="cover",visited=visited,budget=budget)


def verify(points,eps,eta,at_most,receipt,*,turn_limit=None):
    """Direct witness replay for YES. Regenerate the exclusion cover for NO."""
    try:
        p,e,g,rho,W,h=_setup(points,eps,eta,at_most,turn_limit)
        if at_most==1 and receipt.get("reason")=="convexity":
            proof=receipt["proof"]
            return hull.verify(p,e,proof) and encode(receipt)==encode(
                dict(h,status="NO",reason="convexity",proof=proof,visited=0))
        if receipt["status"]=="NO":
            b=receipt.get("budget",0)
            return encode(receipt)==encode(decide(p,e,g,at_most,turn_limit=turn_limit,budget=b))
        if receipt["status"]!="YES":
            return False
        q=receipt["proof"]
        x=list(map(number,receipt["settings"]))
        T=number(receipt["duration_s"])
        if not (1<=_active(x)<=at_most and T>0 and max(map(abs,x[:3]))*T<=W
                and q["status"]=="YES" and registered.verify(p,e+g/2,x,T,g/2,q)):
            return False
        return encode(receipt)==encode(dict(h,status="YES",visited=receipt["visited"],
            count=_active(x),settings=list(map(str,x)),duration_s=str(T),
            translation_mm=q["translation_mm"],upper_mm=q["upper_mm"],proof=q))
    except (KeyError,ValueError,ArithmeticError,TypeError,IndexError,AttributeError):
        return False


def counts(points,eps,eta,*,turn_limit=None,budget=128):
    """Only call a count minimum at the SAME tolerance as the exclusions."""
    p=translation._cloud(points)
    e,g=number(eps),number(eta)
    trials=[]
    for k in range(1,4):
        d=decide(p,e,g,k,turn_limit=turn_limit,budget=budget)
        trials.append(d)
        if d["status"]=="NO" and k==3:
            return dict(status="NO",epsilon_mm=str(e),search=trials)
        if d["status"]=="YES":
            c=d["count"]
            extra=[]
            if c>1:
                extra.append(decide(p,e+g,g,c-1,turn_limit=turn_limit,budget=budget))
            proved=not extra or extra[0]["status"]=="NO"
            return dict(status="MINIMUM" if proved else "FEASIBLE",count=c,
                        epsilon_mm=str(e+g),search=trials,smaller_at_same_tolerance=extra)
    return dict(status="UNKNOWN",search=trials)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points",type=Path,help="JSON array of [x,y] in mm")
    ap.add_argument("--eps",required=True)
    ap.add_argument("--eta",required=True)
    ap.add_argument("--turn-limit")
    ap.add_argument("--budget",type=int,default=128)
    ap.add_argument("--exhaustive",action="store_true")
    a=ap.parse_args()
    print(json.dumps(counts(read_json(a.points,decimal=True),a.eps,a.eta,
                     turn_limit=a.turn_limit,budget=None if a.exhaustive else a.budget),indent=2))
