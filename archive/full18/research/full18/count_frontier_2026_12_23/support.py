"""Search an entire finite programmed phase graph without enumerating supports.

Inputs: labelled grid edges, as in the earlier circulation module, and a
sequence of sets of vertices. Every set must be visited. Edges entering a
forbidden vertex, or departing from one, must already be omitted. Use
rational arithmetic throughout. The reference simplex uses Bland pivots.
"""
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from research.full18.robust_replication_2026_12_23 import circulation as flow

def _possible(A,n,forced):
    # A*x=0, x>=0 and x[forced]>=1. Set x=y+e_forced.
    rows,rhs,basic=[],[],[]
    for r in A:
        b=-r.get(forced,0)
        sign=-1 if b<0 else 1
        z={j:Q(sign*v) for j,v in r.items() if v}
        if not z:
            continue
        basic.append(n+len(rows))
        z[basic[-1]]=Q(1)
        rows.append(z)
        rhs.append(Q(abs(b)))
    # Phase I simplex. Every improvement decreases a nonnegative objective
    # unless degenerate. Bland's rule breaks ties at both choices.
    while any(j>=n and b for j,b in zip(basic,rhs)):
        cost={n+i:Q(1) for i in range(len(rows))}
        for j,r in zip(basic,rows):
            if j>=n:
                for k,v in r.items():
                    cost[k]=cost.get(k,0)-v
        enter=min((k for k,v in cost.items() if v<0),default=None)
        if enter is None:
            return None
        _,_,i=min((rhs[j]/row[enter],basic[j],j) for j,row in enumerate(rows)
                    if row.get(enter,0)>0)
        pivot=rows[i][enter]
        rows[i]={k:v/pivot for k,v in rows[i].items()}
        rhs[i]/=pivot
        basic[i]=enter
        for j,r in enumerate(rows):
            if j==i or enter not in r:continue
            factor=r[enter]
            rhs[j]-=factor*rhs[i]
            for k,v in rows[i].items():
                z=r.get(k,0)-factor*v
                if z:r[k]=z
                else:r.pop(k,None)
    out=[Q(0)]*n
    out[forced]=Q(1)
    for i,v in zip(basic,rhs):
        if i<n:out[i]+=v
    if min(out)<0 or any(sum(out[j]*v for j,v in r.items()) for r in A):
        raise ArithmeticError('invalid primal certificate')
    return out

def _maximal(arcs,h):
    bal=defaultdict(dict)
    drifts=[{} for _ in h]
    for j,(a,b,d) in enumerate(arcs):
        if a!=b:
            bal[a][j]=1
            bal[b][j]=-1
        for r,step,k in zip(drifts,d,h):
            if step!=5*k:
                r[j]=step-5*k
    A=[*bal.values(),*drifts]
    kept=set()
    for i in range(len(arcs)):
        if i in kept:continue
        x=_possible(A,len(arcs),i)
        if x is not None:
            kept.update(j for j,v in enumerate(x) if v)
    return sorted(kept)

def _components(graph,ids):
    # Weak connectivity suffices in the presence of positive flow balance.
    neighbors=defaultdict(list)
    for i in ids:
        a,b,_=graph[i]
        neighbors[a].append(i)
        neighbors[b].append(i)
    while neighbors:
        front=[next(iter(neighbors))]
        active=set()
        pts=set()
        while front:
            p=front.pop()
            if p in pts:continue
            pts.add(p)
            for j in neighbors.pop(p):
                if j in active:continue
                active.add(j)
                a,b,_=graph[j]
                front.append(a if b==p else b)
        yield sorted(active),pts

def solve(M,h,edges,hits):
    h=tuple(h)
    edges=list(edges)
    h,graph=flow._graph(M,h,edges)
    hits=[set(g) for g in hits]
    stack=[list(range(len(edges)))]
    while stack:
        ids=stack.pop()
        for part,pts in _components(graph,ids):
            if any(g.isdisjoint(pts) for g in hits):continue
            trial=[edges[i] for i in part]
            counts=flow.solve(M,h,trial)
            if counts is not None:
                return tuple(part),counts
            kept=_maximal([graph[j] for j in part],h)
            if len(kept)>=len(part):
                raise ArithmeticError('positive support inconsistency')
            if kept:stack.append([part[i] for i in kept])
    return None

def verify(M,h,edges,hits,answer):
    """Validate a positive result by integer identities, without LP."""
    try:
        ids,x=answer
        if any(type(i) is not int or i<0 or i>=len(edges) for i in ids):return False
        trial=[edges[j] for j in ids]
        if not flow.verify_counts(M,h,trial,x):return False
        vertices={tuple(e[0]) for e in trial}
        return all(not vertices.isdisjoint(g) for g in hits)
    except (TypeError,ValueError,IndexError):return False
