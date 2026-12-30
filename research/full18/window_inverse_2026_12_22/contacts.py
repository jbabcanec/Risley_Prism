"""Exact lift tests for selected isolated contacts on safe phase regions.

Each point is (x,y) or (x,y,z). Each coordinate is a rational coefficient tuple for
1,gamma_1,...,gamma_s, common to all points. For a strip x is already
unwrapped. All signs, mod-one tests and constructions use rational arithmetic.
See contacts.md for the independence hypothesis, the separate vertical
test, the remaining geometric queries and the precise scope of each return.
"""
from fractions import Fraction as Q
from math import gcd, lcm


def _differences(points):
    pts = []
    dimension = None
    for p in points:
        if len(p) not in (2,3) or (pts and len(p)!=len(pts[0])):
            raise ValueError("expected a common motor count of two or three")
        pair = []
        for raw in p:
            z = tuple(Q(v) for v in raw)
            if not z or dimension not in (None, len(z)):
                raise ValueError("use one nonempty coefficient basis")
            dimension = len(z)
            pair.append(z)
        pts.append(pair)
    if not pts:
        return (), ()
    return tuple(tuple(tuple(a-b for a, b in zip(p[j], pts[0][j]))
                       for p in pts[1:]) for j in range(len(pts[0])))


def _primitive(v):
    d = lcm(*(q.denominator for q in v))
    z = [int(q*d) for q in v]
    g = gcd(*z)
    if not g:
        raise ValueError("zero direction")
    if next(x for x in z if x) < 0:
        g = -g
    return tuple(x//g for x in z)


def _bezout(v):
    # Back-substitute to keep the number of coefficient updates linear.
    g, steps = 0, []
    for x in v:
        r, t, a, b, c, d = g, abs(x), 1, 0, 0, 1
        while t:
            q = r//t
            r, t, a, b, c, d = t, r-q*t, c, d, a-q*c, b-q*d
        steps.append((a, -b if x < 0 else b))
        g = r
    if g != 1:
        raise ValueError("nonprimitive input")
    z, scale = [], 1
    for a, b in reversed(steps):
        z.append(scale*b)
        scale *= a
    return tuple(reversed(z))


def _lift(vectors, n, modulo=True):
    """Solve each vector_i = n_i * parameter (possibly mod 1)."""
    a = _bezout(n)
    z = tuple(sum(t*u for t, u in zip(a, col)) for col in zip(*vectors))
    for v, k in zip(vectors, n):
        for j, (x, y) in enumerate(zip(v, z)):
            diff = x-k*y
            if diff and (not modulo or j or diff.denominator != 1):
                return None
    return z


def _same(v):
    return v[0].denominator == 1 and not any(v[1:])


def strip(points):
    """Nonvertical graphs only. DIRECTION still requires testing the graph."""
    x, *fast = _differences(points)
    if not any(map(any, x)):
        good = all(_same(v) for row in fast for v in row)
        return dict(status="FAMILY" if good else "INCOMPATIBLE")
    n = _primitive(next(col for col in zip(*x) if any(col)))
    tau = _lift(x, n, modulo=False)
    if tau is not None:
        z = tuple(_lift(y, n) for y in fast)
        if None in z:
            return dict(status="INCOMPATIBLE")
        return dict(status="FAMILY", multiples=n, step=tau, rise=z)
    # Two independent slow differences force each slope to be rational.
    slopes = []
    for y in fast:
        b = next(t/s for d, f in zip(x, y) for s, t in zip(d[1:], f[1:]) if s)
        if not all(_same(tuple(t-b*s for s, t in zip(d, f))) for d, f in zip(x, y)):
            return dict(status="INCOMPATIBLE")
        slopes.append(b)
    return dict(status="DIRECTION", slopes=tuple(slopes))


def _torsion(rows):
    den = lcm(*(v[0].denominator for row in rows for v in row))
    width = len(rows[0][0]) if rows[0] else 1
    def velocity(nums):
        return tuple((Q(k,den),)+(Q(0),)*(width-1) for k in nums)
    if den == 1:
        return dict(status="FAMILY", times=(0,)*len(rows[0]), velocity=velocity([0]*len(rows)))
    mat = tuple(tuple(int(v[0]*den) for v in r) for r in rows)
    w = mat[0]
    for row in mat[1:]:
        g = gcd(den, *w)
        t = den
        while (common := gcd(t, g)) > 1:
            t //= common
        w = tuple((i+t*j) % den for i, j in zip(w, row))
    u = _bezout(w+(den,))[:-1]
    v = tuple(sum(i*j for i, j in zip(row, u)) % den for row in mat)
    if any((i-k*j) % den for row, k in zip(mat,v) for i, j in zip(row,w)):
        return dict(status="INCOMPATIBLE")
    return dict(status="FAMILY", times=w, velocity=velocity(v))


def torus(points):
    """Lift modulo every coordinate. DIRECTION leaves a single coset."""
    rows = _differences(points)
    first = next((col for row in rows for col in list(zip(*row))[1:] if any(col)), None)
    if first is None:
        return _torsion(rows)
    n = _primitive(first)
    z = tuple(_lift(row, n) for row in rows)
    if None not in z:
        return dict(status="FAMILY", times=n, velocity=z)
    m = _primitive(next(col for point in zip(*rows) for col in list(zip(*point))[1:] if any(col)))
    times = tuple(_lift(point, m) for point in zip(*rows))
    if None not in times:
        return dict(status="DIRECTION", direction=m, times=times)
    return dict(status="INCOMPATIBLE")
