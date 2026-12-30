"""Check uniform inequalities for the three-wedge 162 mm radius disk.

Run with python -B wide_proof.py, or call verify(). Only rational and
outward-rounded integer intervals determine pass or fail. See wide_proof.md.
"""

from fractions import Fraction as Q

if __package__:
    from .bounds import Rays, arithmetic, in_prior
else:
    from bounds import Rays, arithmetic, in_prior


LEFT, RIGHT = Q("-.35910205"), Q(".30333505")
HALF_WIDTH = Q("1e-7")
CENTER = (LEFT + RIGHT)/2
SLOPE = Q(".324")
INDEX = Q("1.55")
BITS = 96


def _require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def _cells(center, radius, count):
    step = radius / count
    for i in range(count):
        yield center + (2*i + 1 - count)*step, step


def _orientations(ctx, phases):
    return tuple(ctx.rotation(mid, pad) for mid, pad in phases)


def _angular_derivative(rays, directions, signs):
    """Enclose squared angular derivative for b or c, in radians."""
    x, y, q, w = rays.initial
    dx = dy = dq = dw = rays.ctx.iv(0)
    for (co, si), (r, n2, nu, critical, gap, _), sign in zip(
            directions, rays.stages, signs, strict=True):
        u, v = r*co, r*si
        du, dv = -sign*v, sign*u
        h = (n2 - q.sq() - w.sq()).root()
        dh = -(q*dq + w*dw)/h
        inc = h - u*q - v*w
        dinc = dh - du*q - u*dq - dv*w - v*dw
        root = (inc.sq() - critical).root()
        k = nu/(inc + root)
        dk = -k*dinc/root
        z, dz = h-k, dh-dk
        height = 3 + u*x + v*y
        dheight = du*x + u*dx + dv*y + v*dy
        glass = height/inc
        dglass = (dheight - glass*dinc)/inc
        ex, ey = x + q*glass, y + w*glass
        dex, dey = dx + dq*glass + q*dglass, dy + dw*glass + w*dglass
        air = gap - u*ex - v*ey
        dair = -du*ex - u*dex - dv*ey - v*dey
        _require(min(h.l, inc.l, root.l, z.l)*10 > rays.ctx.S,
                 "an optical guard fell below 0.1")
        _require(min(height.l, air.l)*10 > rays.ctx.S,
                 "a travel numerator or air gap fell below 0.1 mm")
        q, w = q + k*u, w + k*v
        dq, dw = dq + dk*u + k*du, dw + dk*v + k*dv
        flight = air/z
        dflight = (dair - flight*dz)/z
        x, y = ex + q*flight, ey + w*flight
        dx, dy = dex + dq*flight + q*dflight, dey + dw*flight + w*dflight
    return dx.sq() + dy.sq()


def verify():
    ctx = arithmetic(BITS)
    zero = (Q(0), Q(0))
    x = (Q(0),)*3 + (SLOPE,)*3 + (Q(0),)*3 + (INDEX,)*3 + (Q(200), Q(15)) + (Q(0),)*4
    _require(in_prior(x, "december", ctx), "optical parameters outside prior")
    rays = Rays(tuple((v, v) for v in x), "december", ctx)

    def trace(a, b):
        return rays.trace(iter(_orientations(ctx, (a, zero, b))), strict=True)

    # Strictness throughout the zero-finding rectangle, not just the edges.
    trace((LEFT, HALF_WIDTH), (RIGHT, HALF_WIDTH))
    margin = None
    for side in (-1, 1):
        for a in _cells(LEFT, HALF_WIDTH, 16):
            u, v = trace(a, (RIGHT + side*HALF_WIDTH, Q(0)))
            signed = (side*(-u-v)).l
            margin = signed if margin is None else min(margin, signed)
        for b in _cells(RIGHT, HALF_WIDTH, 16):
            u, v = trace((LEFT + side*HALF_WIDTH, Q(0)), b)
            margin = min(margin, (side*(u-3*v)).l)
    _require(margin*10**6 > 19*ctx.S, "insufficient projected face margin")

    mid = CENTER, HALF_WIDTH
    u, v = trace(mid, mid)
    radius_sq = (u.sq() + v.sq()).l
    _require(radius_sq > 26377*ctx.S > 162**2*ctx.S, "insufficient radius")

    bound_squared = common_squared = 0
    for b, pad in _cells(Q(1, 2), Q(1, 2), 256):
        region = ((CENTER - b, HALF_WIDTH + pad), zero,
                  (CENTER + b, HALF_WIDTH + pad))
        direction = _orientations(ctx, region)
        rays.trace(iter(direction), strict=True)
        bound_squared = max(bound_squared, _angular_derivative(rays, direction, (-1, 0, 1)).h)
        common_squared = max(common_squared, _angular_derivative(rays, direction, (1, 0, 1)).h)
    _require(bound_squared < 100**2*ctx.S, "b derivative too large")
    _require(common_squared < 114**2*ctx.S, "c derivative too large")
    return tuple(Q(v, ctx.S) for v in (margin, radius_sq, bound_squared, common_squared))


if __name__ == "__main__":
    margin, radius_sq, speed_sq, common_sq = verify()
    print("Whole rectangle strict, 64 edge pieces, 256 full-period strips.")
    print("Display only: face margin, lower radius squared, b and c derivative upper squares")
    print(float(margin), float(radius_sq), float(speed_sq), float(common_sq))
