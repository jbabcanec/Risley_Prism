"""Unbounded-turn decision after reducing a turn to closed endpoint zones.
A graph edge is (source, target, change of tile index). Supports multigraphs.
"""
from collections import defaultdict,deque
from fractions import Fraction as Q
from itertools import product
if __package__:
    from .bands import P,contains,sweep,lift
else:
    from bands import P,contains,sweep,lift

def adjacency(edges):
    out=defaultdict(list)
    for e in sorted(edges):
        out[e[0]].append(e)
    return out

def tree(out,a):
    q=deque([a])
    pred={a:None}
    while q:
        for e in out.get(q.popleft(),()):
            if e[1] not in pred:
                pred[e[1]]=e
                q.append(e[1])
    return pred

def component(edges,a):
    f=tree(adjacency(edges),a)
    b=tree(adjacency((v,u,-d) for u,v,d in edges),a)
    return f.keys() & b.keys()

def path(out,a,b):
    prev=tree(out,a)
    back=[]
    while b!=a:
        e=prev[b]
        back.append(e)
        b=e[0]
    return back[::-1]

def drift(walk):
    return sum(e[2] for e in walk)

def potential(vertices,edges,sign):
    # A zero-cost extra source reaches every vertex. Find a negative
    # cycle, or a potential making all signed reduced costs nonnegative.
    d=dict.fromkeys(vertices,0)
    back={}
    edges=sorted(edges)
    for _ in vertices:
        last=None
        for e in edges:
            u,v,w=e
            if d[v]>d[u]+sign*w:
                d[v]=d[u]+sign*w
                back[v]=e
                last=v
        if last is None:
            return {e for e in edges if d[e[1]]==d[e[0]]+sign*e[2]},None
    for _ in vertices: last=back[last][0]
    end=last
    cyc=[]
    while True:
        cyc.append(back[last])
        last=back[last][0]
        if last==end: break
    if sign*drift(cyc)>=0: raise ArithmeticError('cycle extraction')
    return None,cyc[::-1]

def excursion(edges,anchor,marked):
    """An actual closed walk visiting at least one marked edge, or None."""
    if any(d not in (-1,0,1) for u,v,d in edges):
        raise ValueError('edge weight')
    vertices=component(edges,anchor)
    sub={e for e in edges if e[0] in vertices and e[1] in vertices}
    if not sub & marked: return None
    loops=[]
    for sign in (1,-1):
        tight,cyc=potential(vertices,sub,sign)
        if cyc is None:
            comp=component(tight,anchor)
            options=[e for e in tight & marked if e[0] in comp and e[1] in comp]
            if not options: return None
            e=min(options)
            out=adjacency(tight)
            return path(out,anchor,e[0])+[e]+path(out,e[1],anchor)
        loops.append(cyc)
    # Visit both sign cycles so the sign of the access path does not matter.
    e=min(sub & marked)
    out=adjacency(sub)
    walk=path(out,anchor,e[0])+[e]
    locations=[]
    tail=e[1]
    for cyc in loops:
        walk.extend(path(out,tail,cyc[0][0]))
        tail=cyc[0][0]
        locations.append(len(walk))
    walk.extend(path(out,tail,anchor))
    w=drift(walk)
    if w==0: return walk
    i=int(w<0)
    cycle,at=loops[i],locations[i]
    return walk[:at]+cycle*abs(w)+walk[at:]+walk*(abs(drift(cycle))-1)

def cuts(relations,extra=()):
    seed={Q(0),*extra}
    for zones in relations:
        for i,j,w in zones:
            if w!=P: raise ValueError('expected a full turn')
            seed.update(i+j)
    return sorted({(c+k*P)%1 for c in seed for k in range(5)})

def edges_for(zones,vertices):
    return {(u,v,d) for u,v,d in product(vertices,vertices,(-1,0,1))
            if any(contains(z,u,v+d) for z in zones)}

def solve(zones,marked,anchor=None):
    """Fixed-gate version. One full-turn marked relation per requirement.
    Each supplied marked relation must be a subrelation of the ordinary one.
    For variable-time continuous hits, see Decision.md.
    """
    marked=list(marked) or [zones]
    if isinstance(anchor,float): raise TypeError('use rational anchor')
    vertices=cuts([zones]+marked,[] if anchor is None else [Q(anchor)])
    edges=edges_for(zones,vertices)
    labels=[edges_for(z,vertices) for z in marked]
    if any(not z<=edges for z in labels): raise ValueError('unsafe mark')
    for a in (vertices if anchor is None else [Q(anchor)%1]):
        walks=[]
        for label in labels:
            w=excursion(edges,a,label)
            if w is None: break
            if not (w[0][0]==w[-1][1]==a and not drift(w) and label.intersection(w)
                and all(e[1]==f[0] for e,f in zip(w,w[1:])) and len(w)<=8*len(vertices)**2):
                raise ArithmeticError('invalid witness')
            walks.append(w)
        else: return walks
    return None

def plan(slabs,gates,anchor=None):
    """Rational PL bands and periodic gates at named times in a turn.
    Returns continuous lifted knots (s,y) with s increasing, or None.
    """
    gates=list(gates) or [None]
    marked=[sweep(slabs,g) for g in gates]
    walks=solve(sweep(slabs),marked,anchor)
    if walks is None: return None
    points=[]
    turn=tile=0
    for walk,gate,rels in zip(walks,gates,marked):
        hit=False
        for u,v,d in walk:
            special=not hit and any(contains(z,u,v+d) for z in rels)
            row=lift(slabs,u,v+d,gate if special else None)
            points.extend((t+turn,y+tile) for t,y in row[:-1])
            hit|=special
            tile+=d
            turn+=1
        if not hit or tile: raise ArithmeticError('invalid excursion')
    return points+[(Q(turn),points[0][1])]
