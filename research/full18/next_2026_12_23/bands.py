"""Exact lifted interval relations. Durations in mean turns, offsets in turns.
No floating arithmetic. A zone (I,J,w) means a in I, b in J, |a-b|<=w.
"""
from fractions import Fraction as Q
from itertools import product

P=Q(1,5)
UNIT=(Q(0),Q(1))

def interval(a,b):
    if isinstance(a,float) or isinstance(b,float):
        raise TypeError("provide rational numbers")
    a,b=Q(a),Q(b)
    if a>b: raise ValueError("empty interval")
    return a,b

def meet(i,j):
    return max(i[0],j[0]),min(i[1],j[1])

def expand(i,w):
    return i[0]-w,i[1]+w

def valid(i):
    return i[0]<=i[1]

def join(left,right):
    i,j,v=left
    k,l,w=right
    m=meet(j,k)
    if not valid(m): return None
    a,b=meet(i,expand(m,v)),meet(l,expand(m,w))
    if valid(a) and valid(b) and valid(meet(a,expand(b,w+v))):
        return a,b,w+v

def compose(left,right):
    return {z for x,y in product(left,right) if (z:=join(x,y)) is not None}

def gate(intervals):
    return {(interval(*i),interval(*i),Q(0)) for i in intervals}

def band(samples):
    """Continuous piecewise affine tube [(time, low, high),...].
    Pairwise inequalities suffice at vertices, including the triangular
    halves of each diagonal time square. Returns the two exact endpoint caps.
    """
    if any(isinstance(x,float) for triple in samples for x in triple):
        raise TypeError("use rationals")
    rows=[(Q(s),interval(l,h)) for s,l,h in samples]
    if len(rows)<2 or any(s>=t for (s,_),(t,_) in zip(rows,rows[1:])):
        raise ValueError("need increasing times")
    if any(i[0]>j[1]+P*abs(t-s) for (s,i),(t,j) in product(rows,repeat=2)):
        return None
    def cap(t):
        return (max(i[0]-P*abs(t-s) for s,i in rows),
                min(i[1]+P*abs(t-s) for s,i in rows))
    a,b=rows[0][0],rows[-1][0]
    return cap(a),cap(b),P*(b-a)

def sweep(slabs,mark=None):
    """Each slab is a list of alternative tubes (one per y-component).
    Neighbouring slabs meet only by common endpoints. The optional mark
    (time, list of offsets intervals) applies at a slab boundary.
    Curves must be split at all contacts, including isolated touches.
    Supply all lifts meeting the window [-1,2], clipped if necessary.
    """
    t=Q(0)
    zones=gate([UNIT])
    used=False
    for tubes in slabs:
        if not tubes: return set()
        if mark and t==mark[0]:
            zones=compose(zones,gate(mark[1]))
            used=True
        u=Q(tubes[0][-1][0])
        if any(b[0][0]!=t or b[-1][0]!=u for b in tubes):
            raise ValueError("misaligned slabs")
        zones=compose(zones,{z for b in tubes if (z:=band(b)) is not None})
        t=u
    if t!=1: raise ValueError("expected one turn")
    if mark and t==mark[0]:
        zones=compose(zones,gate(mark[1]))
        used=True
    if mark and not used: raise ValueError("split the slab at the requested gate first")
    return zones

def contains(zone,x,y):
    i,j,w=zone
    return i[0]<=x<=i[1] and j[0]<=y<=j[1] and abs(x-y)<=w

def lift(slabs,x,y,mark=None):
    """Reconstruct piecewise linear knots for one accepted transition."""
    x,y=interval(x,x)[0],interval(y,y)[0]
    if not any(contains(z,x,y) for z in sweep(slabs,mark)):
        raise ValueError("transition absent")
    reach=[(x,x)]
    history=[]
    for tubes in slabs:
        step=[]
        for b in tubes:
            z=band(b)
            if z is None: continue
            i,j,w=z
            for r in reach:
                a=meet(i,r)
                if not valid(a): continue
                for cap in (mark[1] if mark and mark[0]==b[-1][0] else [j]):
                    end=meet(meet(expand(a,w),j),cap)
                    if valid(end): step.append((end,a,b,w))
        history.append(step)
        reach=set(e for e,*_ in step)
    end=y
    out=[]
    for step in reversed(history):
        e,a,b,w=next(s for s in step if s[0][0]<=end<=s[0][1])
        start=max(a[0],end-w)
        samples=[(Q(t),Q(l),Q(h)) for t,l,h in b]
        samples[0]=(samples[0][0],start,start)
        samples[-1]=(samples[-1][0],end,end)
        out.append([(s,max(l-P*abs(s-t) for t,l,h in samples)) for s,_,_ in samples[:-1]])
        end=start
    return [v for seq in reversed(out) for v in seq]+[(Q(1),y)]
