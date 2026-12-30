"""Certify a complete finite-time Snell trajectory against an unordered cloud.

The comparison uses symmetric Euclidean Hausdorff distance to the registered
points. The scan is the image of [0,duration], with no closing edge or
assumption that any motor returns. A missing proof is inconclusive.
"""
from fractions import Fraction as Q
from hashlib import sha256

from research.full18.blind_shape_2026_12_22.verify_curve import _Cloud, _box_error, _root
from research.full18.geometric_2026_12_22.pathproof import _global
from research.full18.realizability_2026_12_22.engine.bounds import (
    Impossible, Rays, Wide, arithmetic, in_prior,
)
from research.full18.realizability_2026_12_22.engine.problem import encode
from research.full18.realizability_2026_12_22.engine.proof import rational

_BITS, _MAX_NODES, _DEPTH = 88, 100000, 18
_KIND = "window_snell_cloud_v1"


def _check(points,eps,x,duration):
    ctx = arithmetic(_BITS)
    if not in_prior(x,"december",ctx):
        return None
    ray = Rays([(v,v) for v in x],"december",ctx)
    cap = (eps*ctx.S).__floor__()
    cloud = _Cloud(points,ctx.S,cap)
    try:
        # Constant launch contributes its full position and momentum norms
        # but no time derivatives. The majorant uses absolute signed rates
        # and holds on any interval. Its travel claim is checked separately.
        M,universal = _global(ray,x[:3])
    except (Impossible,Wide):
        M,universal = None,False
    initial = 64 if M is None else max(1,_root(
        2*M*duration.numerator**2,max(1,cap)*duration.denominator**2))
    if initial>_MAX_NODES:
        return None

    def endpoint(t):
        box = ray.trace(ray.orientations(t,t),strict=True)
        p = tuple((u.l+u.h)//2 for u in box)
        return p,_box_error(box,p)

    nodes = deepest = leaves = worst = 0
    pending = []

    def visit(a,b,left,right,depth=0,reverse=False):
        nonlocal nodes,deepest,leaves,worst
        nodes += 1
        if nodes>_MAX_NODES or depth>_DEPTH:
            raise Wide
        deepest = max(deepest,depth)
        p,pa = left
        q,pb = right
        valid = universal
        if not universal:
            try:
                box = ray.trace(ray.orientations(a,b),strict=True)
                valid = True
            except Wide:
                pass
        if valid:
            # A common pointwise displacement bound works in both directions.
            if M is None:
                w = max(_box_error(box,p),_box_error(box,q))
            else:
                h = b-a
                den = 8*h.denominator**2
                w = max(pa,pb)+(M*h.numerator**2+den-1)//den
            bound,maybe = cloud.check(p,q,w+cloud.pad,cap)
            if bound is None:
                raise Wide
            if reverse or bound<=cap:
                if not reverse:
                    leaves += 1
                    worst = max(worst,bound)
                if maybe and depth<_DEPTH:
                    pending.append((a,b,left,right,depth,maybe))
                return
        t = (a+b)/2
        mid = endpoint(t)
        visit(a,t,left,mid,depth+1,reverse)
        visit(t,b,mid,right,depth+1,reverse)

    a = Q(0)
    left = endpoint(a)
    for j in range(1,initial+1):
        b = duration*j/initial
        right = endpoint(b)  # Evaluate the actual end, even for complete turns.
        visit(a,b,left,right)
        a,left = b,right
    # Revisit only proven arcs where a point still needs a reverse witness.
    while pending and None in cloud.reverse:
        batch,pending = pending,[]
        for a,b,left,right,depth,ids in batch:
            if any(cloud.reverse[i] is None for i in ids):
                t = (a+b)/2
                mid = endpoint(t)
                visit(a,t,left,mid,depth+1,True)
                visit(t,b,mid,right,depth+1,True)
    if None in cloud.reverse:
        return None
    backward = max(cloud.reverse)
    data = [_KIND,list(map(str,x)),str(duration),str(eps),
            [[str(u),str(v)] for u,v in points]]
    return dict(kind=_KIND,metric="euclidean",bits=_BITS,
                input_sha256=sha256(encode(data).encode()).hexdigest(),
                duration_s=str(duration),turns=[str(v*duration) for v in x[:3]],
                unique_points=len(points),global_travel=universal,
                initial=initial,depth=deepest,nodes=nodes,leaves=leaves,
                curve_to_points_mm=str(Q(worst,ctx.S)),
                points_to_curve_mm=str(Q(backward,ctx.S)),
                upper_mm=str(Q(max(worst,backward),ctx.S)))


def certify(points,eps,x,duration):
    """Return a replayable proof or None. Inputs use mm, s and signed turns/s.

    x has the 18 native December fields in engine.proof.FIELDS order.
    Duplicates and permutations do not affect the result. Supply positive
    rational duration and nonnegative epsilon. Decimal text is exact.
    """
    points = tuple(sorted(set(tuple(map(rational,p)) for p in points)))
    eps,duration = rational(eps),rational(duration)
    x = tuple(map(rational,x))
    if not points or any(len(p)!=2 for p in points) or len(x)!=18 or eps<0 or duration<=0:
        raise ValueError("expected planar points, 18 settings, nonnegative error and positive duration")
    try:
        return _check(points,eps,x,duration)
    except (Impossible,Wide):
        return None


def verify(points,eps,x,duration,proof):
    """Rebuild all bounds. No search or caller-supplied precision is trusted."""
    try:
        if proof["kind"]!=_KIND:
            return False
        check = certify(points,eps,x,duration)
        return check is not None and encode(check)==encode(proof)
    except (KeyError,TypeError,ValueError,IndexError,AttributeError,ArithmeticError):
        return False
