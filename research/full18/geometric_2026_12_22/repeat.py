"""Decide whether any continuous periodic trajectory covering a full period fits.

The free-space test compares a prefix to a suffix of the input polyline.
It allows arbitrary continuous nondecreasing reparametrizations onto both
paths. No clock, optical model or motor bounds enter the proof.
"""
from hashlib import sha256
from math import lcm

from research.full18.realizability_2026_12_22.engine.problem import encode
from research.full18.realizability_2026_12_22.engine.proof import rational


_ZERO = (0,0)


def _later(a,b):
    """Max of two numbers represented as m - sqrt(c), c nonnegative."""
    if a[0]<b[0]:
        a,b = b,a
    h = a[0]-b[0]
    u = a[1]-b[1]-h*h
    return b if u>=0 and u*u>=4*h*h*b[1] else a


def _le(a,b):
    """Check m_a - sqrt(c_a) <= m_b + sqrt(c_b) without rounding."""
    h = a[0]-b[0]
    if h<=0:
        return True
    u = h*h-a[1]-b[1]
    return u<=0 or u*u<=4*a[1]*b[1]


def _euclidean(points,R):
    edges = []
    for (x,y),(z,w) in zip(points,points[1:]):
        u,v = z-x,w-y
        edges.append((x,y,u,v,u*u+v*v))
    r2 = R*R

    def edge(k,i):
        x,y,u,v,a = edges[i]
        s,t = points[k]
        s,t = s-x,t-y
        delta = s*s+t*t-r2
        if not a:
            return (_ZERO,(1,0)) if delta<=0 else None
        b = u*s+v*t
        c = b*b-a*delta
        if c<0 or (b<0 and b*b>c) or (b>a and (b-a)**2>c):
            return None
        # On edge i the parameter denominator is a, independent of k.
        # Its upper bound 1 is automatic for every lower endpoint.
        hit = b,c
        return _later(_ZERO,hit),hit
    return edge


def _axis(points,R):
    edges = []
    for (x,y),(z,w) in zip(points,points[1:]):
        u,v = z-x,w-y
        span = lcm(abs(u) or 1,abs(v) or 1)
        edges.append((x,y,u,v,span))

    def edge(k,i):
        x,y,u,v,span = edges[i]
        s,t = points[k]
        lo,hi = 0,span
        for offset,direction in ((s-x,u),(t-y,v)):
            if direction==0:
                if abs(offset)>R:
                    return None
                continue
            if direction<0:
                offset,direction = -offset,-direction
            factor = span//direction
            lo = max(lo,(offset-R)*factor)
            hi = min(hi,(offset+R)*factor)
        if lo<=hi:
            return (lo,0),(hi,0)
        return None
    return edge


def _advance(hit,prior):
    """Earliest point on a boundary reachable from the preceding cell."""
    if hit is None:
        return None
    lo,hi = hit
    if prior is None:
        return lo
    v = _later(lo,prior)
    return v if _le(v,hi) else None


def _sweep(edge,n,j,limit,start,*,same_only=False):
    """Earliest reachable top exit from row j or all free starts (start=None).

    With same_only, exit through column j. Otherwise allow columns 0..limit.
    The start/exit ordering requirement is checked separately.
    """
    bottom = {}
    cells = 0
    for r in range(j,n):
        initial = edge(0,r) if start is None else (start if r==j else None)
        if initial is not None:
            left = initial[0]
            i,last = 0,max(bottom,default=0)
        elif bottom:
            left = None
            i,last = min(bottom),max(bottom)
        elif start is None:
            continue
        else:
            return None,cells
        top = {}
        while i<=limit and (left is not None or i<=last):
            below = bottom.get(i)
            if left is not None or below is not None:
                cells += 1
                # Nonempty left means all free points on top are reachable.
                # Nonempty bottom gives the analogous result on the right.
                v = _advance(edge(r+1,i),None if left is not None else below)
                if v is not None:
                    if r+1==n and (not same_only or i==j):
                        return (i,v),cells
                    top[i] = v
                if i<limit:
                    left = _advance(edge(i+1,r),None if below is not None else left)
            i += 1
        bottom = top
    return None,cells


def _problem(points,eps,metric):
    y = tuple(tuple(map(rational,p)) for p in points)
    eps = rational(eps)
    if metric not in ("euclidean","axis"):
        raise ValueError("expected euclidean or axis metric")
    if not y or any(len(p)!=2 for p in y) or eps<0:
        raise ValueError("expected a nonempty polyline and nonnegative allowance")
    D = lcm((2*eps).denominator,*(v.denominator for p in y for v in p))
    pts = [(int(x*D),int(y0*D)) for x,y0 in y]
    R = int(2*eps*D)
    dx,dy = (u-v for u,v in zip(pts[0],pts[-1]))
    close = max(abs(dx),abs(dy))<=R if metric=="axis" else dx*dx+dy*dy<=R*R
    return y,eps,close,pts,R


def _joint(pts,metric,forward,backward):
    """Test the jointly attainable earliest prefix end and latest suffix start."""
    i,a = forward
    k,(h,c) = backward
    j = len(pts)-2-k
    if i<j:
        return dict(condition="ordered_disjoint_cells",
                    suffix_start_edge=j,prefix_end_edge_at_most=i)
    if i>j:
        # The two closed edge windows can still touch at a shared vertex.
        if i==j+1 and _le(a,_ZERO) and _le((h,c),_ZERO):
            return dict(condition="ordered_common_vertex",vertex=i)
        return None
    # On the same edge the denominators of the two sweeps coincide. If
    # the reverse exit is (h - sqrt(c))/d, the forward start is locally
    # ((d-h) + sqrt(c))/d.
    u,v = (abs(a1-a0) for a1,a0 in zip(pts[j+1],pts[j]))
    d = lcm(u or 1,v or 1) if metric=="axis" else (u*u+v*v or 1)
    if _le(a,(d-h,c)):
        return dict(condition="ordered_same_edge",
                    suffix_start_edge=j,prefix_end_edge=j)
    return None


def _all_starts(pts,R,metric):
    """Two sweeps suffice because extremal paths intersect. See repeat.md."""
    n = len(pts)-1
    factory = _axis if metric=="axis" else _euclidean
    first,cells = _sweep(factory(pts,R),n,0,n-1,None)
    if first is None:
        return None,cells
    last,m = _sweep(factory(pts[::-1],R),n,0,n-1,None)
    if last is None:
        raise ArithmeticError("forward and reverse reachability disagree")
    return _joint(pts,metric,first,last),cells+m


def fits(points,eps,*,metric="euclidean"):
    """Exact quadratic-time decision for arbitrary continuous periodic motion.

    Assume duration at least one period and continuous monotone matching
    with pauses. A True result carries no optical feasibility guarantee.
    """
    _,_,close,pts,R = _problem(points,eps,metric)
    return close or _all_starts(pts,R,metric)[0] is not None


def _decide(points,eps,metric):
    """Return (exclusion, existence) with exactly one nonempty entry."""
    y,eps,close,pts,R = _problem(points,eps,metric)
    if close:
        return None,dict(condition="closed_with_correction")
    factory = _axis if metric=="axis" else _euclidean
    edge = factory(pts,R)
    reverse = None
    n = len(y)-1
    cells = 0
    limit = -1
    rows = []
    for j in range(n):
        prior = limit
        if edge(n,j) is not None:
            limit = j
        if limit<0:
            continue
        start = edge(0,j)
        if start is None:
            continue
        rows.append((j,limit,prior,start))
    # Keep the sparse sweep counts of archived proofs. A fixed number
    # of restricted passes still has quadratic worst-case time. Switch
    # to two unrestricted sweeps when many starts are available.
    if len(rows)>8:
        fit,cells = _all_starts(pts,R,metric)
        if fit is not None:
            return None,fit
    for j,limit,prior,start in (rows if len(rows)<=8 else ()):
        exit_point,m = _sweep(edge,n,j,limit,start)
        cells += m
        if exit_point is None:
            continue
        i,a = exit_point
        if i<j:
            return None,dict(condition="ordered_disjoint_cells",
                             suffix_start_edge=j,prefix_end_edge_at_most=prior)
        if not _le(a,start[1]):
            continue
        # Same edge. Reflect (s,t) to (n-t,n-s), reverse the path and
        # compute the latest viable start rather than the latest free one.
        if reverse is None:
            reverse = factory(pts[::-1],R)
        k = n-1-j
        rev_exit,m = _sweep(reverse,n,k,k,reverse(0,k),same_only=True)
        cells += m
        if rev_exit is None:
            raise ArithmeticError("forward and reverse reachability disagree")
        fit = _joint(pts,metric,exit_point,rev_exit)
        if fit is not None:
            return None,fit
    data = [[str(x),str(v)] for x,v in y]
    return dict(kind="periodic_overlap_v1",metric=metric,epsilon_mm=str(eps),
                input_sha256=sha256(encode(data).encode()).hexdigest(),
                starts=len(rows),cells=cells),None


def reject(points,eps,*,metric="euclidean"):
    """JSON proof of exclusion, or None if a continuous periodic fit exists.

    Each supplied quantity uses the engine's exact decimal convention.
    The claim requires observation for at least one complete period.
    """
    return _decide(points,eps,metric)[0]


def relaxed_fit(points,eps,*,metric="euclidean"):
    """Return the reason for existence, or None when no periodic fit exists.

    No optical, regularity or speed constraints. This gives an upper bound
    only on the relaxed geometric obstruction. It is never an optical YES.
    """
    return _decide(points,eps,metric)[1]


def verify(points,eps,cert,*,metric="euclidean"):
    """Recheck the geometry, including all segment interiors."""
    try:
        if cert["kind"]!="periodic_overlap_v1":
            return False
        proof = reject(points,eps,metric=metric)
        return proof is not None and encode(cert)==encode(proof)
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError):
        return False
