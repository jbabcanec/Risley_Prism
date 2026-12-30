"""Finite-window Euclidean Hausdorff decision with unknown translation.

The scanner and duration are fixed. YES gives a rational shift taking the
scanner to within eps+eta of the target. NO excludes every real shift at
eps. Either answer is valid in the gap. UNKNOWN makes no claim.

On each time interval an outward-rounded box contains every transmitted
spot and certifies every strict travel condition. Its rational midpoint
is retained only when all four corners lie within eta/4. Every spot is
covered, and each retained center has a spot on its own interval. Thus
the symmetric Hausdorff error is <= eta/4 with the same bound after any
translation. Register that finite cloud at eps+eta/2. If possible, round
the algebraic translation with Euclidean loss <= eta/4. The triangle
inequality proves both decision implications.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import ceil, isqrt

from . import translation
from .verify import _box_error
from research.full18.realizability_2026_12_22.engine.bounds import (
    Impossible, Rays, Wide, arithmetic, domain, in_prior,
)
from research.full18.realizability_2026_12_22.engine.problem import encode
from research.full18.realizability_2026_12_22.engine.proof import rational

_KIND = "window_translation_gap_v1"


class _Stop(Exception):
    pass


def _data(points,eps,x,duration,eta):
    target = translation._cloud(points)
    x = tuple(map(rational,x))
    e,T,g = map(rational,(eps,duration,eta))
    if len(x)!=18 or T<=0 or e<0 or g<=0:
        raise ValueError("expected 18 settings, positive duration and gap, nonnegative epsilon")
    body = [_KIND,list(map(str,x)),str(T),str(e),str(g),
            [[str(a),str(b)] for a,b in target]]
    header = dict(format=_KIND,input_sha256=sha256(encode(body).encode()).hexdigest(),
                  duration_s=str(T),epsilon_mm=str(e),eta_mm=str(g))
    return target,e,x,T,g,header


def _sample(x,T,g,max_nodes,max_depth):
    # For a strictly valid scan, compactness gives positive guard minima.
    # Interval widths and rounding errors both vanish along shrinking cells.
    start = max(88,40+g.denominator.bit_length()-g.numerator.bit_length())
    # The slope and tilt limits have outward and inward dyadic bounds.
    # A legal rational may be arbitrarily close to either irrational cap.
    while not in_prior(x,"december",arithmetic(start)):
        if any(v<l or v>h for v,(l,h) in zip(x,domain("december",arithmetic(start)))):
            raise _Stop("prior_not_certified")
        start *= 2
    rays = {}
    points = set()
    nodes = leaves = deepest = 0
    error = Q(0)
    stack = [(Q(0),T,0)]
    while stack:
        a,b,depth = stack.pop()
        nodes += 1
        if max_nodes is not None and nodes>max_nodes:
            raise _Stop("node_cap")
        if max_depth is not None and depth>max_depth:
            raise _Stop("depth_cap")
        deepest = max(deepest,depth)
        bits = start+8*(depth//8)
        if bits not in rays:
            ctx = arithmetic(bits)
            rays[bits] = Rays([(z,z) for z in x],"december",ctx)
        ray = rays[bits]
        try:
            box = ray.trace(ray.orientations(a,b),strict=True)
        except Impossible:
            raise _Stop("invalid_travel") from None
        except Wide:
            box = None
        if box is not None:
            center = tuple((u.l+u.h)//2 for u in box)
            radius = Q(_box_error(box,center),ray.ctx.S)
            if 4*radius<=g:
                points.add(tuple(Q(z,ray.ctx.S) for z in center))
                error = max(error,radius)
                leaves += 1
                continue
        m = (a+b)/2
        stack.extend(((m,b,depth+1),(a,m,depth+1)))
    summary = dict(nodes=nodes,leaves=leaves,depth=deepest,
                   unique_points=len(points),error_mm=str(error))
    return sorted(points),summary


def _round(w,g):
    # Floor sqrt(h) to a rational grid. The l1 coefficient norm controls
    # Euclidean rounding loss even when one coefficient is negative.
    h = int(w["radicand"])
    u,v = map(Q,w["coefficient"])
    n = max(1,ceil(4*(abs(u)+abs(v))/g))
    k = isqrt(h*n*n)
    loss = Q(0) if k*k==h*n*n else (abs(u)+abs(v))/n
    a,b = map(Q,w["base"])
    return [str(a+u*Q(k,n)),str(b+v*Q(k,n))],loss


def _proof(header,summary,inner,e,g):
    receipt = dict(header,status=inner["status"],sampling=summary,registration=inner)
    if inner["status"]=="YES":
        shift,loss = _round(inner["t"],g)
        upper = e+g/2+Q(summary["error_mm"])+loss
        if upper>e+g:
            raise ArithmeticError("gap budget exceeded")
        receipt.update(translation_mm=shift,rounding_mm=str(loss),upper_mm=str(upper))
    return receipt


def decide(points,eps,x,duration,eta,*,max_nodes=50000,max_pairs=10000,max_depth=72):
    """Decide up to an additive gap in mm, with H(scanner+t,points).

    Each cap can be None. Uncapped refinement requires a strictly valid
    trajectory. Use finite limits for settings that might touch a guard.
    The pair cap limits circle intersections in the registration stage.
    """
    for value in (max_nodes,max_pairs,max_depth):
        if value is not None and (type(value) is not int or value<0):
            raise ValueError("caps must be nonnegative integers or None")
    target,e,x,T,g,header = _data(points,eps,x,duration,eta)
    try:
        cloud,summary = _sample(x,T,g,max_nodes,max_depth)
    except _Stop as err:
        return dict(header,status="UNKNOWN",reason=str(err))
    inner = translation.decide(cloud,target,e+g/2,max_pairs=max_pairs)
    if inner["status"]=="UNKNOWN":
        return dict(header,status="UNKNOWN",reason="pair_cap")
    return _proof(header,summary,inner,e,g)


def verify(points,eps,x,duration,eta,receipt):
    """Rebuild the interval cover, check the algebraic shift or replay NO."""
    try:
        target,e,x,T,g,header = _data(points,eps,x,duration,eta)
        if receipt["status"] not in ("YES","NO") or receipt["input_sha256"]!=header["input_sha256"]:
            return False
        steps = receipt["sampling"]
        nodes,depth = steps["nodes"],steps["depth"]
        if type(nodes) is not int or type(depth) is not int or not 0<=depth<nodes:
            return False
        cloud,summary = _sample(x,T,g,nodes,depth)
        inner = receipt["registration"]
        if not translation.verify(cloud,target,e+g/2,inner):
            return False
        return encode(receipt)==encode(_proof(header,summary,inner,e,g))
    except (_Stop,KeyError,TypeError,ValueError,IndexError,AttributeError,ArithmeticError):
        return False
