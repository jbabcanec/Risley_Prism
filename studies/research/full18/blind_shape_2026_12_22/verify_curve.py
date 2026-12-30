"""Verify the Euclidean Hausdorff distance of a closed scan to a finite set.

A proof covers the entire optical trajectory and every supplied position.
Positions are unordered and have no edges. All arithmetic is integer,
rational or outward-rounded dyadic. See verify_curve.md.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt

from research.full18.geometric_2026_12_22.pathproof import _global
from research.full18.realizability_2026_12_22.engine.bounds import (
    Impossible, Rays, Wide, arithmetic, in_prior,
)
from research.full18.realizability_2026_12_22.engine.problem import encode
from research.full18.realizability_2026_12_22.engine.proof import rational

_BITS = 88
_MAX_EDGES = 100000
_DEPTH = 18


def _root(n, d=1):
    """Smallest integer r with r^2 >= n/d for nonnegative integers n, d>0."""
    return isqrt((n-1)//d)+1 if n else 0


def _envelope(a, lines):
    """Ceil maximum of the nearest distance along a chord of squared length a.

    Squared distances share quadratic part a*t^2. The lower envelope of
    their affine parts changes only at rational breakpoints. Each piece
    attains its maximum at an endpoint.
    """
    lines.sort()
    lo = min(c for b,c in lines)
    hi = min(a-2*b+c for b,c in lines)
    squared = max(lo, hi)
    hull = []
    for b,c in lines:
        if hull and b==hull[-1][0]:
            continue  # The lowest parallel line came first.
        while hull:
            pb,pc,u,v = hull[-1]
            n,d = c-pc,2*(b-pb)
            if not v or n*v>u*d:
                break
            hull.pop()
        if not hull:
            n,d = 0,0
        hull.append((b,c,n,d))
    for b,c,n,d in hull:
        if 0<n<d:
            # Evaluate at n/d and ceil its square before the final root.
            k = a*n*n - 2*b*n*d + c*d*d
            squared = max(squared, (k+d*d-1)//(d*d))
    return _root(squared)


class _Cloud:
    def __init__(self, points, S, cap):
        self.step = max(1,2*cap)
        self.pad = 0
        self.cells = {}
        self.reverse = [None]*len(points)
        for i,(x,y) in enumerate(points):
            u,v = (x*S).__floor__(),(y*S).__floor__()
            if S%x.denominator or S%y.denominator:
                self.pad = 2
            self.cells.setdefault((u//self.step,v//self.step),[]).append((i,u,v))

    def candidates(self,p,q,r):
        """A superset of all point centers within r of the chord."""
        s = self.step
        x0,x1 = (min(p[0],q[0])-r)//s,(max(p[0],q[0])+r)//s
        y0,y1 = (min(p[1],q[1])-r)//s,(max(p[1],q[1])+r)//s
        if (x1-x0+1)*(y1-y0+1) > len(self.cells):
            for (x,y),cell in self.cells.items():
                if x0<=x<=x1 and y0<=y<=y1:
                    yield from cell
        else:
            for x in range(x0,x1+1):
                for y in range(y0,y1+1):
                    yield from self.cells.get((x,y),())

    def check(self,p,q,w,cap):
        """Bound chord -> cloud and record possible reverse witnesses."""
        u,v = q[0]-p[0],q[1]-p[1]
        a = u*u+v*v
        r = cap+w
        lines,maybe = [],[]
        for i,x,y in self.candidates(p,q,r):
            x,y = x-p[0],y-p[1]
            b,c = x*u+y*v,x*x+y*y
            if b<=0:
                n,d = c,1
            elif b>=a:
                n,d = c-2*b+a,1
            else:
                n,d = a*c-b*b,a
            if n>r*r*d:
                continue
            lines.append((b,c))
            bound = _root(n,d)+w
            if bound<=cap:
                if self.reverse[i] is None or bound<self.reverse[i]:
                    self.reverse[i] = bound
            elif self.reverse[i] is None:
                maybe.append(i)
        if not lines:
            return None,maybe
        return _envelope(a,lines)+w,maybe


def _box_error(box,p):
    return _root(sum(max(z.h-k,k-z.l)**2 for z,k in zip(box,p)))


def _certify(points,eps,x,period):
    ctx = arithmetic(_BITS)
    turns = [rate*period for rate in x[:3]]
    if any(t.denominator!=1 for t in turns) or not in_prior(x,"december",ctx):
        return None
    ray = Rays([(v,v) for v in x],"december",ctx)
    cap = (eps*ctx.S).__floor__()
    cloud = _Cloud(points,ctx.S,cap)
    try:
        M,universal = _global(ray,x[:3])
    except (Wide,Impossible):
        M,universal = None,False
    if M is None:
        initial = 64
    else:
        # Start with a nominal curvature cost <= 1/16 of the allowance.
        initial = max(1,_root(2*M*period.numerator**2,
                              max(1,cap)*period.denominator**2))
    if initial>_MAX_EDGES:
        return None

    def position(t):
        box = ray.trace(ray.orientations(t,t),strict=True)
        p = tuple((z.l+z.h)//2 for z in box)
        return p,_box_error(box,p)

    nodes = deepest = worst = leaves = 0
    queue = []
    def visit(ta,tb,a,b,depth,reverse_only=False):
        nonlocal nodes, deepest, worst, leaves
        nodes += 1
        if nodes>_MAX_EDGES or depth>_DEPTH:
            raise Wide
        deepest = max(deepest,depth)
        p,pa = a
        q,pb = b
        valid = universal
        if not universal:
            try:
                box = ray.trace(ray.orientations(ta,tb),strict=True)
                valid = True
            except Wide:
                pass
        if valid:
            if M is not None:
                h = tb-ta
                d = 8*h.denominator**2
                w = max(pa,pb)+(M*h.numerator**2+d-1)//d
            else:
                w = max(_box_error(box,p),_box_error(box,q))
            w += cloud.pad
            bound,maybe = cloud.check(p,q,w,cap)
            if bound is None:
                raise Wide
            if reverse_only or bound<=cap:
                if not reverse_only:
                    worst = max(worst,bound)
                    leaves += 1
                if maybe and depth<_DEPTH:
                    queue.append((ta,tb,a,b,depth,maybe))
                return
        mid = (ta+tb)/2
        c = position(mid)
        visit(ta,mid,a,c,depth+1,reverse_only)
        visit(mid,tb,c,b,depth+1,reverse_only)

    ta = Q(0)
    first = a = position(ta)
    for j in range(1,initial+1):
        tb = j*period/initial
        b = first if j==initial else position(tb)
        visit(ta,tb,a,b,0)
        ta,a = tb,b
    # Resolve cloud points near the limit using only relevant subdivisions.
    # The parent proof of trajectory coverage already holds on these arcs.
    while queue and None in cloud.reverse:
        pending,queue = queue,[]
        for ta,tb,a,b,h,ids in pending:
            if any(cloud.reverse[i] is None for i in ids):
                mid = (ta+tb)/2
                c = position(mid)
                visit(ta,mid,a,c,h+1,True)
                visit(mid,tb,c,b,h+1,True)
    if None in cloud.reverse:
        return None
    backward = max(cloud.reverse)
    data = [list(map(str,x)),str(period),str(eps),
            [[str(u),str(v)] for u,v in points]]
    return dict(kind="closed_snell_cloud_v1",bits=_BITS,metric="euclidean",
                input_sha256=sha256(encode(data).encode()).hexdigest(),
                unique_points=len(points),turns=list(map(int,turns)),
                global_travel=universal,initial=initial,depth=deepest,
                nodes=nodes,leaves=leaves,
                curve_to_points_mm=str(Q(worst,ctx.S)),
                points_to_curve_mm=str(Q(backward,ctx.S)),
                upper_mm=str(Q(max(worst,backward),ctx.S)))


def certify(points,eps,x,period):
    """Prove both Hausdorff directions, or return None if inconclusive.

    Units are mm, seconds and turns/s. Use the 18 native December fields
    in the same order as engine.proof.FIELDS. All motor phases must close.
    Ordering and exact duplicates have no effect on the cloud.
    """
    points = tuple(sorted(set(tuple(map(rational,p)) for p in points)))
    eps,period = rational(eps),rational(period)
    x = tuple(map(rational,x))
    if not points or any(len(p)!=2 for p in points) or len(x)!=18 or eps<0 or period<=0:
        raise ValueError("expected planar points, 18 settings, nonnegative error and positive period")
    try:
        return _certify(points,eps,x,period)
    except (Impossible,Wide):
        return None


def verify(points,eps,x,period,proof):
    """Recompute every bound and require the exact same JSON evidence."""
    try:
        if proof["kind"]!="closed_snell_cloud_v1":
            return False
        result = certify(points,eps,x,period)
        return result is not None and encode(result)==encode(proof)
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError,AttributeError):
        return False
