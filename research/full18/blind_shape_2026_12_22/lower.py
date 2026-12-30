"""Certified lower bounds on the number of active wedges in a closed scan.

See lower.md. Requires a centered, normal launch, known optical origin,
and the image of a complete motor cycle. Coordinates are an unordered
finite set compared in symmetric Euclidean Hausdorff distance.
"""
from bisect import bisect_left, bisect_right
from hashlib import sha256
from math import isqrt, lcm

from research.full18.realizability_2026_12_22.engine.problem import (
    Problem, encode,
)


def _data(points, eps, count):
    if type(count) is not int or count not in (1, 2):
        raise ValueError("expected a count of 1 or 2")
    p = Problem(points, eps, ordered=False)
    if not p.points:
        raise ValueError("empty target")
    d = lcm((2*p.epsilon).denominator,
            *(v.denominator for row in p.points for v in row))
    R = int(2*p.epsilon*d)
    xy = {(int(x*d), int(y*d)) for x, y in p.points}
    pts = sorted((x*x+y*y, x, y) for x, y in xy)
    digest = sha256(encode([d, R, pts]).encode()).hexdigest()
    return pts, R, dict(format="wedge-closed-lower-1", count=count,
                        input_sha256=digest, epsilon_mm=str(p.epsilon))


def _sgn(x):
    return (x > 0) - (x < 0)


def _sign(a, b, u):
    """Sign of a + b*sqrt(u), using only integers."""
    if not u or not b:
        return _sgn(a)
    if not a or (a > 0) == (b > 0):
        return _sgn(b)
    return _sgn(a)*_sgn(a*a - b*b*u)


# Quadratic endpoints are (a + s*sqrt(u))/d with d positive.
_START = (-1, 0, 0, 1)
_END = (1, 0, 0, 1)


def _cmp(t, v):
    a, s, u, d = t
    c, r, w, k = v
    h, b, f = a*k-c*d, s*k, -r*d
    y = _sign(h, b, u)
    if not f or not w:
        return y
    if not y or y == _sgn(f):
        return _sgn(f)
    return y*_sign(h*h+b*b*u-f*f*w, 2*h*b, u)


def _poly(p, q, sign, R2):
    """A*t²+2*B*t+C equals (1+t²) times the squared-distance excess."""
    r, x, y = p
    v, a, b = q
    z = r+v-R2
    h = 2*sign*(x*a-y*b)
    return z+h, -2*sign*(x*b+y*a), z-h


def _at(poly, t):
    A, B, C = poly
    a, s, u, d = t
    return _sign(A*(a*a+u) + 2*B*a*d + C*d*d, 2*s*(A*a+B*d), u)


def _roots(poly):
    A, B, C = poly
    if A:
        det = B*B-A*C
        if det >= 0:
            b = -B*_sgn(A)
            yield (b, -1, det, abs(A))
            if det:
                yield (b, 1, det, abs(A))
    elif B:
        yield (-C*_sgn(B), 0, 0, 2*abs(B))


def _advance(pts, radii, R, i, sign, t):
    """First feasible parameter for point i strictly after an excluded t.

    A return of t means the point is already matched at t. None means
    this point excludes the entire remaining chart, including +1.
    """
    p = pts[i]
    r = p[0]
    R2 = R*R
    span = isqrt(4*R2*r)
    lo = bisect_left(radii, r+R2-span) if r>R2 else 0
    hi = bisect_right(radii, r+R2+span)
    best = None
    for j in range(lo, hi):
        poly = _poly(p, pts[j], sign, R2)
        if _at(poly, t) <= 0:
            return t
        for z in _roots(poly):
            if _cmp(z, t)>0 and _cmp(z, _END)<=0:
                if best is None or _cmp(z, best)<0:
                    best = z
                break
    return best


def _grid(pts, R):
    """A search accelerator. Replay uses only the radial filter in _advance."""
    step = 2*max(1, R)
    grid = {}
    for q in pts:
        _, x, y = q
        grid.setdefault((x//step, y//step), []).append(q)
    return grid


def _unmatched(pts, order, R, grid, sign, t):
    """List points lacking a reflected partner, with an exact final test."""
    # Approximate t to 1/M. Reflection on this chart is 2-Lipschitz in
    # direction, hence the point moves by < max(R,1). A partner within R
    # belongs to one of the nine bins of width 2*max(1,R).
    a, s, u, d = t
    M = (2*isqrt(pts[-1][0]) + 2)//max(1, R) + 1
    b, c = a*M+s*isqrt(u*M*M), d*M
    C, S = sign*(c*c-b*b), 2*sign*b*c
    den = (c*c+b*b)*2*max(1, R)
    R2 = R*R
    for i in order:
        p = pts[i]
        _, x, y = p
        j, k = (C*x+S*y)//den, (S*x-C*y)//den
        if not any(_at(_poly(p, q, sign, R2), t) <= 0
                   for v in range(j-1, j+2) for w in range(k-1, k+2)
                   for q in grid.get((v, w), ())):
            yield i


def _walk(pts, radii, R, grid, sign):
    # Spread the initial probes across the entire range of radii.
    n = len(pts)
    step = max(1, n//48)
    priority = list(range(n-1, -1, -step))
    used = set(priority)
    order = priority + [i for i in range(n) if i not in used]
    proof = []
    t = _START
    while True:
        best = t
        for k, i in enumerate(_unmatched(pts, order, R, grid, sign, t)):
            z = _advance(pts, radii, R, i, sign, t)
            if z is None:
                return proof+[i]
            if _cmp(z, best)>0:
                best, witness = z, i
            if k>=3:
                break
        if best == t:
            return None
        proof.append(witness)
        t = best


def _radius(pts, R):
    a, b = pts[0][0], pts[-1][0]
    z = b-a-R*R
    return z>0 and z*z>4*a*R*R


def _one(pts, R):
    if _radius(pts, R):
        return dict(kind="radial_spread")
    # A moving complete circle is invariant under the half-turn. Exclude
    # a stationary spot separately by a witnessed pair farther than 2 eps.
    i = len(pts)-1
    _, x, y = pts[i]
    j = next((j for j, (_, a, b) in enumerate(pts)
              if (a-x)**2+(b-y)**2 > R*R), None)
    if j is not None:
        for k in (i, j):
            _, u, v = pts[k]
            if all((a+u)**2+(b+v)**2>R*R for _, a, b in pts):
                return dict(kind="missing_antipode", pair=[i,j], point=k)
    return None


def exclude(points, eps, count):
    """Return a replayable exclusion of <= count active wedges or None.

    count is 1 or 2. A missing proof carries no optical existence claim.
    The reflection test decides its necessary geometric condition exactly.
    """
    pts, R, header = _data(points, eps, count)
    if count == 1:
        one = _one(pts, R)
        return None if one is None else dict(header, **one)
    grid = _grid(pts, R)
    radii = [p[0] for p in pts]
    charts = []
    for sign in (1, -1):
        proof = _walk(pts, radii, R, grid, sign)
        if proof is None:
            return None
        charts.append(proof)
    return dict(header, kind="no_reflection", charts=charts)


def verify(points, eps, count, proof):
    """Check an exclusion from exact inputs. No numerical package required."""
    try:
        pts, R, header = _data(points, eps, count)
        if count == 1:
            one = _one(pts, R)
            return one is not None and encode(proof)==encode(dict(header, **one))
        charts = proof["charts"]
        if (type(charts) is not list or len(charts)!=2 or
                encode(proof)!=encode(dict(header, kind="no_reflection", charts=charts))):
            return False
        radii = [p[0] for p in pts]
        for sign, path in zip((1,-1), charts):
            if type(path) is not list or not path:
                return False
            t = _START
            for i in path:
                if type(i) is not int or not 0<=i<len(pts) or t is None:
                    return False
                z = _advance(pts, radii, R, i, sign, t)
                if z is not None and _cmp(z,t)<=0:
                    return False
                t = z
            if t is not None:
                return False
        return True
    except (TypeError, ValueError, IndexError, KeyError, ArithmeticError):
        return False
