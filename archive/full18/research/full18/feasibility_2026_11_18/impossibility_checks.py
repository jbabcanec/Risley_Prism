"""Direct feasibility certificates from the workpiece and original native prior."""

from fractions import Fraction as Q
from math import isqrt


def rational_sqrt(x):
    if x < 0:
        return None
    a, b = isqrt(x.numerator), isqrt(x.denominator)
    return Q(a, b) if a*a == x.numerator and b*b == x.denominator else None


def flat_prediction(chart):
    """Exact flat-stack output when the glass-slope factors are rational.

    The caller verifies native prior membership. All axial flight lengths are
    then strictly positive, with flat entries and exits and no critical rays.
    """
    if any(Q(chart[f"r{j}"]) != 0 for j in (1, 2, 3)):
        return None
    tx, ty = Q(chart["tx"]), Q(chart["ty"])
    gain = 6 + 2*Q(chart["g"]) + Q(chart["d"])
    if tx or ty:
        s = tx*tx + ty*ty
        for j in (1, 2, 3):
            n = Q(chart[f"n{j}"])
            k = rational_sqrt(n*n + (n*n-1)*s)
            if k is None or k <= 0:
                return None
            gain += 3/k
    return Q(chart["bx"]) + gain*tx, Q(chart["by"]) + gain*ty


def flat_witness(observations, epsilon):
    point = []
    for axis in (0, 1):
        lo = max(p[axis] for p in observations) - epsilon
        hi = min(p[axis] for p in observations) + epsilon
        if lo > hi:
            return None
        point.append(min(max(Q(0), lo), hi))

    max_tilt = Q(23, 50)
    tx, ty = (max(-max_tilt, min(x/242, max_tilt)) for x in point)
    s = tx*tx + ty*ty
    n = 1 + 12/(24+25*s)
    k = (36+35*s)/(24+25*s)
    gain = 236 + 9/k
    bx, by = point[0]-gain*tx, point[1]-gain*ty
    if max(abs(bx), abs(by)) > 5:
        return None
    chart = {"tx": tx, "ty": ty, "bx": bx, "by": by, "d": 200, "g": 15}
    for j in (1, 2, 3):
        chart.update({f"r{j}": 0, f"p{j}": 0, f"v{j}": 0, f"n{j}": n})
    return {"status": "YES", "method": "flat_stack_intersection",
            "chart": {k: str(v) for k,v in chart.items()}}


def rotor(half_tangent):
    return ((1-half_tangent**2)/(1+half_tangent**2),
            2*half_tangent/(1+half_tangent**2))


def circle_error_if_within(chart, observations, epsilon):
    """Exact maximum error or None, for rational single-moving-prism circles.

    The caller checks the native prior. A return value certifies every sample.
    """
    if any(Q(chart[k]) != 0 for k in ("r1", "r2", "tx", "ty", "bx", "by")):
        return None
    r, n = Q(chart["r3"]), Q(chart["n3"])
    normal = rational_sqrt(1-r*r*(n*n-1))
    if normal is None or normal <= 0:
        return None
    z = (r*r*n+normal)/(1+r*r)
    if z <= 0:
        return None
    radius = Q(chart["d"])*r*(n-z)/z
    xc, yc = rotor(Q(chart["p3"]))
    x, y = radius*xc, radius*yc
    c, s = rotor(Q(chart["v3"]))
    maximum = Q(0)
    for obsx, obsy in observations:
        maximum = max(maximum, abs(x-obsx), abs(y-obsy))
        if maximum > epsilon:
            return None
        x, y = c*x-s*y, s*x+c*y
    return maximum


def circle_witness(observations, epsilon):
    x, y = observations[0]
    radius = rational_sqrt(x*x+y*y)
    if radius is None or not 0 < radius <= 52:
        return None
    sgn = 1 if x >= 0 else -1
    phase = sgn*y/(radius+sgn*x)
    x1, y1 = observations[1]
    denom = radius**2 + x*x1+y*y1
    if denom == 0:
        return None
    speed = (x*y1-y*x1)/denom
    if abs(phase) > Q(3,20) or abs(speed) > Q(3,5):
        return None
    tau = sgn*radius/400
    n = Q(9,5)
    r = 2*tau/((n-1)+(n+1)*tau**2)
    chart = {"tx": 0, "ty": 0, "bx": 0, "by": 0, "d": 200*(1-tau**2), "g": 2}
    for j in (1, 2):
        chart.update({f"r{j}": 0, f"p{j}": 0, f"v{j}": 0, f"n{j}": Q(3,2)})
    chart.update({"r3": r, "p3": phase, "v3": speed, "n3": n})
    if circle_error_if_within(chart, observations, epsilon) is None:
        return None
    return {"status": "YES", "method": "single_prism_circle",
            "chart": {k: str(v) for k,v in chart.items()}}


def first_spot_bound():
    """Prior-only constant H for |F_y(0)| < H + 7 |F_x(0)| / 4."""
    a = Q(7, 4)
    kick, hmin = Q(93, 200), Q(83, 100)
    y0, y1, y2 = Q(43, 100), Q(23, 40), Q(18, 25)
    b1 = max((1+a)*y0/hmin, (y1+2*a*kick)/Q(1,5))
    b2 = max((y1+2*a*kick)/hmin, a, (y2+a*kick)/Q(1,2))
    b3 = max((y2+a*kick)/hmin, a)
    return (1+a)*(5+6*Q(47,100)) + 18*b1 + 18*b2 + 203*b3


def support_check(times, observations, epsilon):
    """Global physical screen bounds, with the initial-phase bound only at time zero."""
    slope = Q(7,4)
    support = first_spot_bound()
    for j, (t, (x, y)) in enumerate(zip(times, observations, strict=True)):
        lower = abs(y) - epsilon - slope*(abs(x)+epsilon)
        if t == 0 and lower > support:
            return {"status": "NO", "method": "first_spot_support", "sample": j,
                    "horizontal_factor": str(slope), "observed_support_lower": str(lower),
                    "necessary_epsilon_lower": str((abs(y)-slope*abs(x)-support)/(1+slope)),
                    "global_support_upper": str(support)}

    # Positive direction guards for the whole weak transmitted prior give
    # z1>1/5, z2>1/76, z3>1/17500. Each prism's two axial lengths sum
    # to <=18,18,203 respectively, and each glass slope norm is < 1.21.
    radial = 13 + 18*5 + 18*76 + 203*17500
    for j, p in enumerate(observations):
        lower_squared = sum(max(abs(t)-epsilon, 0)**2 for t in p)
        if lower_squared > radial**2:
            return {"status": "NO", "method": "screen_radius_support", "sample": j,
                    "observed_squared_radius_lower": str(lower_squared),
                    "global_radius_upper": str(radial)}
    return None


def fast_checks(observations, epsilon):
    """Return a YES proposal, certified global NO, or None to continue searching."""
    if isinstance(epsilon, (bool,float)) or any(isinstance(x, (bool,float)) for p in observations for x in p):
        raise TypeError("use exact rational values for the observations and allowance")
    epsilon = Q(epsilon)
    if epsilon < 0 or len(observations) != 200 or any(len(p) != 2 for p in observations):
        raise ValueError("expected 200 screen pairs and nonnegative hard coordinate error")
    observations = [tuple(map(Q,p)) for p in observations]
    return (support_check((Q(k,20) for k in range(200)), observations, epsilon)
            or flat_witness(observations, epsilon) or circle_witness(observations, epsilon))
