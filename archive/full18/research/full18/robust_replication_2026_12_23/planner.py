"""Exact graph test in calibrated mm, followed by a programmable three-wedge scan."""
from collections import defaultdict
from fractions import Fraction as F
from math import isqrt, lcm

def rational(x):
    return F(str(x))

def squared(p,q):
    return (p[0]-q[0])**2+(p[1]-q[1])**2

def cloud(points):
    p = sorted(set((rational(a),rational(b)) for a,b in points))
    if not p:
        raise ValueError('empty target')
    return p

def tour(points,epsilon):
    """Return a closed walk through every point, or None for disconnection."""
    p,e = cloud(points),rational(epsilon)
    if e < 0:
        raise ValueError("negative tolerance")
    if len(p)==1:
        return p
    if e==0:
        return None
    # A cell is a clique. One cross edge is enough whenever two cells touch.
    D = lcm(e.denominator,*(v.denominator for pt in p for v in pt))
    px = [(int(D*x),int(D*y)) for x,y in p]
    u = int(D*e)
    bins = defaultdict(list)
    for i,(x,y) in enumerate(px):
        bins[x//u,y//u].append(i)
    adj = [[] for _ in p]
    def link(i,j):
        adj[i].append(j)
        adj[j].append(i)
    for group in bins.values():
        for j in group[1:]:
            link(group[0],j)
    todo = [next(iter(bins))]
    seen = set(todo)
    threshold = 4*u*u
    while todo:
        a,b = todo.pop()
        for x in range(a-2,a+3):
            for y in range(b-2,b+3):
                key = x,y
                if key in seen or key not in bins:
                    continue
                bridge = next(((i,j) for i in bins[a,b] for j in bins[key]
                               if squared(px[i],px[j])<=threshold),None)
                if bridge:
                    link(*bridge)
                    todo.append(key)
                    seen.add(key)
    if len(seen)!=len(bins):
        return None
    result,stack = [],[(0,-1)]
    while stack:
        node,parent = stack.pop()
        result.append(p[node])
        if parent is None:
            continue
        for j in adj[node]:
            if j!=parent:
                stack.extend(((node,None),(j,node)))
    return result

def ceil_sqrt(x):
    k = isqrt(x.numerator//x.denominator)
    return k+int(k*k<x)

def schedule(points,epsilon,reserve):
    """Every segment has an integral number of ticks. Pad the last turn at rest."""
    walk = tour(points,epsilon)
    if walk is None:
        raise ValueError("No connected scan exists at the specified geometric allowance")
    if any(x*x+y*y>64 for x,y in walk):
        raise ValueError("Register the target in the 8 mm disk or use a different design")
    r = rational(reserve)
    if r<=0:
        raise ValueError("positive implementation reserve required")
    n = max(8,ceil_sqrt(256/r))
    steps = []
    for a,b in zip(walk,walk[1:]):
        num = ceil_sqrt(squared(a,b)*(n/F('5.652'))**2)
        steps.append((a,b,num))
    ticks = sum(k for _,_,k in steps)
    pad = (-ticks)%n if ticks else n
    if pad:
        steps.append((walk[0],walk[0],pad))
    return n,steps,ticks+pad

def targets(steps):
    for a,b,k in steps:
        dx,dy = (b[0]-a[0])/k,(b[1]-a[1])/k
        for i in range(k):
            yield a[0]+i*dx,a[1]+i*dy
