"""Continuous hits and unlimited revolutions for periodic affine phase bands.

Each slab is a list of affine safe tubes, in the format
[ (s0,low0,high0), (s1,low1,high1) ]. Use successive slabs from 0 to 1.
Supply every periodic copy meeting -1 <= y <= 2, splitting at every contact
or change of slope. Interior components within a slab must be disjoint.
Each target is a list of affine tubes in the same format on arbitrary closed
subintervals of [0,1], possibly single times. They are intersected with safety.
Use rational numbers only. See Decision.md for prerequisites and proof.
"""
from fractions import Fraction as Q
from itertools import product
from collections import deque
if __package__:
    from .bands import P,UNIT,band,gate,compose,meet,expand,valid,contains,lift
else:
    from bands import P,UNIT,band,gate,compose,meet,expand,valid,contains,lift

def tube(pair):
    if len(pair)!=2 or any(isinstance(x,float) for r in pair for x in r):
        raise ValueError('two rational endpoints required')
    a,b=[tuple(map(Q,r)) for r in pair]
    if not (0<=a[0]<=b[0]<=1 and a[1]<=a[2] and b[1]<=b[2]):
        raise ValueError('invalid endpoint')
    if a[0]==b[0] and a!=b: raise ValueError('inconsistent point gate')
    return a,b

def at(pair,t):
    (a,l,h),(b,m,n)=pair
    u=(t-a)/(b-a) if b!=a else Q(0)
    return t,l+u*(m-l),h+u*(n-h)

def tables(slabs):
    prefix=[gate([UNIT])]
    pieces=[]
    s=Q(0)
    for slab in slabs:
        if not slab: return None
        t=slab[0][1][0]
        if s>=t or any(b[0][0]!=s or b[1][0]!=t for b in slab):
            raise ValueError('misaligned slabs')
        order=sorted(slab,key=lambda b:at(b,(s+t)/2)[1])
        for a,b in zip(order,order[1:]):
            if (a[0][2]>b[0][1] or a[1][2]>b[1][1] or
                at(a,(s+t)/2)[2]>=at(b,(s+t)/2)[1]):
                raise ValueError('split or merge the bands before searching')
        parts={band(b) for b in slab}-{None}
        pieces.append(parts)
        prefix.append(compose(prefix[-1],parts))
        s=t
    if s!=1: raise ValueError('missing part of turn')
    suffix=[gate([UNIT])]
    for part in reversed(pieces):
        suffix.append(compose(part,suffix[-1]))
    return prefix,suffix[::-1]

def loop_graph(zones):
    diag=sorted({meet(i,j) for i,j,w in zones if valid(meet(i,j))})
    def edge(x,y):
        tile=x//1
        return any(contains(z,x-tile,y-tile) for z in zones)
    adj={r:{} for r in diag}
    for i,u in enumerate(diag):
        for v in diag[i+1:]:
            for k in (0,-1,1):
                # Choose closest endpoints for this particular lift.
                x=max(u[0],min(u[1],v[0]+k))
                y=max(v[0]+k,min(v[1]+k,x))
                if abs(x-y)<=P and edge(x,y) and edge(y,x):
                    adj[u][v]=(x,y,k)
                    adj[v][u]=(y-k,x-k,-k)
                    break
    return adj

def contact(d,left,right,b,h):
    """Eliminate both slab endpoints, then the loop start, then the hit
    height. Each remaining comparison is affine in the hit time."""
    i,j,v=left
    k,l,w=right
    (s,low,high),(u,lo,hi)=b
    a,c=meet(j,(low,high)),meet(k,(lo,hi))
    if not valid(a) or not valid(c): return
    f=meet(meet(d,meet(i,l)),meet(expand(a,v),expand(c,w)))
    if not valid(f): return
    t0,t1=max(s,h[0][0]),min(u,h[1][0])
    if t0>t1: return
    def caps(t):
        return (at(b,t)[1:],at(h,t)[1:],expand(a,P*(t-s)),expand(c,P*(u-t)),
                expand(f,P*t),expand(f,P*(1-t)))
    lo,hi=t0,t1
    start,end=caps(t0),caps(t1)
    for r,q in product(range(len(start)),repeat=2):
        g0=start[r][0]-start[q][1]
        g1=end[r][0]-end[q][1]
        if min(g0,g1)>0: return
        if max(g0,g1)>0:
            split=t0+(t1-t0)*g0/(g0-g1)
            if g0>0: lo=max(lo,split)
            else: hi=min(hi,split)
            if lo>hi: return
    z=max(x for x,_ in caps(lo))
    x=max(f[0],z-P*min(lo,1-lo))
    return x,lo,z

def find(d,slabs,tabs,target):
    prefix,suffix=tabs
    for i,slab in enumerate(slabs):
        for left,right,b,h in product(sorted(prefix[i]),sorted(suffix[i+1]),slab,target):
            w=contact(d,left,right,b,h)
            if w is not None: return w

def split_at(slabs,t):
    result=[]
    for slab in slabs:
        if slab[0][0][0]<t<slab[0][1][0]:
            result.extend([[(b[0],at(b,t)) for b in slab],[(at(b,t),b[1]) for b in slab]])
        else: result.append(slab)
    return result

def route(slabs,root,pred,hits):
    # Every move is a fresh forward turn even when returning on the tree.
    start=root[0]
    points=[(Q(0),start)]
    def turn(y,hit=None):
        time,x=points[-1]
        base=x//1
        cells=slabs
        mark=None
        if hit is not None:
            t,z=hit
            cells=split_at(slabs,t)
            mark=(t,[(z-base,z-base)])
        path=lift(cells,x-base,y-base,mark)
        points.extend((time+t,base+z) for t,z in path[1:])
    def move(y):
        while points[-1][1]!=y:
            x=points[-1][1]
            turn(x+min(P,max(-P,y-x)))
    for d,(x,t,z) in hits:
        chain=[]
        while d!=root:
            d,e=pred[d]
            chain.append(e)
        offset=0
        for a,b,k in reversed(chain):
            move(a+offset)
            if a!=b: turn(b+offset)
            offset+=k
        move(x+offset)
        turn(x+offset,(t,z+offset))
        for a,b,k in chain:
            offset-=k
            move(b+offset)
            if a!=b: turn(a+offset)
        move(start)
    if len(points)==1: turn(start)
    return points

def solve(slabs,targets):
    """A closed piecewise linear witness in real lifts, or None if impossible."""
    slabs=[[tube(b) for b in s] for s in slabs]
    targets=[[tube(h) for h in r] for r in targets]
    tabs=tables(slabs)
    if not tabs: return None
    adj=loop_graph(tabs[0][-1])
    seen=set()
    for root in adj:
        if root in seen: continue
        todo=deque([root])
        pred={root:None}
        while todo:
            u=todo.popleft()
            for v,e in adj[u].items():
                if v not in pred:
                    pred[v]=(u,e)
                    todo.append(v)
        seen.update(pred)
        hits=[]
        for target in targets:
            for d in pred:
                hit=find(d,slabs,tabs,target)
                if hit is not None:
                    hits.append((d,hit))
                    break
            else: break
        if len(hits)==len(targets):
            return route(slabs,root,pred,hits)
    return None
