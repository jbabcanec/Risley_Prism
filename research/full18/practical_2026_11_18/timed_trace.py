"""Outward dyadic ray enclosures for a candidate on any rational clock.

Use an integer k/20 rotation followed by the small residual rotation. No
common clock denominator appears in the trigonometric approximation order.
"""

from fractions import Fraction as Q
from functools import lru_cache
from math import factorial
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]/"risley_lattice"), str(HERE.parent/"total_decision_2026_11_18"),
                str(HERE.parent/"feasibility_2026_11_18")]
from validated_arithmetic import Dyadic, DyadicContext
from optical_graph import NATIVE, exact
from witness import exact_prior, native_display


def _divide(x, denominator):
    """Same two outward roundings as dyadic division, directly on stored integers."""
    ctx = x.context
    if isinstance(denominator, int):
        lo = hi = denominator * ctx.scale
    else:
        lo, hi = denominator.lo, denominator.hi
    if lo <= 0 <= hi:
        raise ZeroDivisionError("dyadic divisor encloses zero")
    # A stored endpoint h denotes h/S. The reciprocal in scaled units is S²/h.
    scale2 = 1 << (2 * ctx.bits)
    inverse = Dyadic(ctx, scale2 // hi, -((-scale2) // lo))
    return x * inverse


def rotation(z, w):
    # Both exact factors have modulus one. Intersection also prevents very
    # large integer powers from causing interval blow-up at fixed precision.
    result = z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0]
    out = []
    for v in result:
        s = v.context.scale
        out.append(Dyadic(v.context, max(-s,v.lo), min(s,v.hi)))
    return tuple(out)


def cayley(ctx, q):
    return ctx.interval((1-q*q)/(1+q*q)), ctx.interval(2*q/(1+q*q))


def small_atan(ctx, v):
    # All admitted native speed charts satisfy |v| < 0.62. The exact
    # alternating series remainder has magnitude at most its next term.
    if abs(v) >= Q(5,8):
        raise ValueError("speed outside the small arctangent chart")
    x = ctx.interval(v)
    total, power, factor = x, x, -(x*x)
    for j in range(1, ctx.bits+2):
        power = power*factor
        term = _divide(power, 2*j+1)
        radius = max(abs(term.lo), abs(term.hi))
        if radius <= 4 or j == ctx.bits+1:
            return total + Dyadic(ctx,-radius,radius)
        total = total+term


def small_rotor(ctx, x):
    size = max(abs(x.lo), abs(x.hi))
    if not size:
        return ctx.interval(1), ctx.interval(0)
    if size > ctx.scale:
        raise ArithmeticError("residual time rotation exceeded one radian")
    # Use a dyadic power-of-two bound. For a tiny timestamp jitter, even
    # the first or second Taylor polynomial can have sub-ulp remainder.
    power = (size-1).bit_length()-ctx.bits
    sin_term, cos_term = x, ctx.interval(1)
    sine, cosine = sin_term, cos_term
    minus_square = -(x*x)
    j = 0
    while True:
        degree = 2*j+2
        if factorial(degree) << (-power*degree) >= ctx.scale:
            guard = Dyadic(ctx,-1,1)
            return cosine+guard, sine+guard
        j += 1
        sin_term = _divide(sin_term*minus_square, (2*j)*(2*j+1))
        cos_term = _divide(cos_term*minus_square, (2*j-1)*(2*j))
        cosine, sine = cosine+cos_term, sine+sin_term


def timed_rotors(ctx, p, v, times):
    start, step = cayley(ctx,p), cayley(ctx,v)
    parts = []
    for t in times:
        k = round(20*t)
        parts.append((k, 40*t-2*k))
    powers = [step]
    for _ in range(1, max((abs(k).bit_length() for k,_ in parts), default=0)):
        powers.append(rotation(powers[-1],powers[-1]))
    angle = small_atan(ctx,v) if any(d for _,d in parts) else None

    @lru_cache(maxsize=None)
    def regular(k):
        w = start
        for j in range(abs(k).bit_length()):
            if (abs(k) >> j) & 1:
                c, s = powers[j]
                w = rotation(w,(c,s if k > 0 else -s))
        return w

    @lru_cache(maxsize=None)
    def residual(d):
        return small_rotor(ctx,angle*d)

    return [rotation(regular(k),residual(d)) if d else regular(k) for k,d in parts]


def trace(times, chart, bits):
    """Return all sample enclosures and guard lower bounds, or None on uncertainty."""
    if bits not in (80, 128, 192, 256) or type(bits) is not int:
        raise ValueError("unsupported precision")
    times = tuple(map(exact,times))
    if set(chart) != set(NATIVE):
        raise ValueError("expected all eighteen chart coordinates")
    chart = {k:exact(v) for k,v in chart.items()}
    if not exact_prior(chart, 256):
        return None
    return trace_rays(times, chart, bits)


def trace_rays(times, chart, bits, *, faces=None, geometry_intervals=None):
    """Optical enclosures for an already checked native chart, optionally recording face radius²."""
    if type(bits) is not int or bits < 32:
        raise ValueError("dyadic ray precision must be at least 32 bits")
    ctx = DyadicContext(bits)
    geometry_intervals = {} if geometry_intervals is None else geometry_intervals
    if set(geometry_intervals) - {"bx", "by", "g", "d"}:
        raise ValueError("only affine geometry may use an interval input")
    box = {k: ctx.interval(*geometry_intervals[k]) if k in geometry_intervals else ctx.interval(v)
           for k,v in chart.items()}
    normals = []
    for j in (1,2,3):
        r = box[f"r{j}"]
        if r.lo == r.hi == 0:
            normals.append([(r, r)] * len(times))
            continue
        rotors = timed_rotors(ctx,chart[f"p{j}"],chart[f"v{j}"],times)
        normals.append([(r*c,r*s) for c,s in rotors])
    tx, ty = box["tx"], box["ty"]
    den = (1+tx*tx+ty*ty).sqrt()
    q0 = _divide(tx, den), _divide(ty, den)
    p0 = box["bx"]+6*tx, box["by"]+6*ty
    three = ctx.interval(3)
    stages = []
    for j in (1,2,3):
        n2 = box[f"n{j}"]*box[f"n{j}"]
        contrast = n2-1
        normal2 = 1+box[f"r{j}"]*box[f"r{j}"]
        stages.append((n2, contrast, normal2*contrast, box["d" if j==3 else "g"]))
    minima, outputs = {}, []

    def guard(key, value):
        if value.lo <= 0:
            raise ArithmeticError("uncertain physical guard")
        minima[key] = min(minima.get(key,value.lo), value.lo)

    try:
        for i in range(len(times)):
            x,y = p0
            qx,qy = q0
            for j,(n2,contrast,critical_term,gap) in enumerate(stages):
                ux,uy = normals[j][i]
                if faces is not None:
                    faces.append(x*x+y*y)
                h2 = n2-qx*qx-qy*qy
                guard("glass_radicand",h2)
                h = h2.sqrt()
                incoming = h-ux*qx-uy*qy
                guard("incoming_normal",incoming)
                discr = incoming*incoming-critical_term
                guard("outgoing_normal_squared",discr)
                kick = _divide(contrast, incoming+discr.sqrt())
                z = h-kick
                guard("outgoing_axial",z)
                glass_height = three+ux*x+uy*y
                guard("internal_traversal",glass_height)
                glass = _divide(glass_height,incoming)
                x,y = x+glass*qx,y+glass*qy
                if faces is not None:
                    height = ux*x+uy*y
                    faces.append(x*x+y*y+height*height)
                air_height = gap-ux*x-uy*y
                guard("external_traversal",air_height)
                qx,qy = qx+kick*ux,qy+kick*uy
                air = _divide(air_height,z)
                x,y = x+air*qx,y+air*qy
            outputs.append((x,y))
    except ArithmeticError:
        return None
    return outputs,{k:str(Q(v,ctx.scale)) for k,v in minima.items()}


def timed_result(times, pairs, epsilon, chart, bits=None):
    for precision in ((bits,) if bits is not None else (80,128,192,256)):
        proven = trace(times,chart,precision)
        if proven is None:
            continue
        outputs,guards = proven
        maximum = Q(0)
        for hit,row in zip(outputs,pairs,strict=True):
            for interval,target in zip(hit,row,strict=True):
                lower, upper = interval.lower, interval.upper
                if upper < target-epsilon or lower > target+epsilon:
                    return None
                maximum = max(maximum,abs(lower-target),abs(upper-target))
        if maximum <= epsilon:
            c = {k:exact(v) for k,v in chart.items()}
            encoded = {k:str(v) for k,v in c.items()}
            return {"status":"YES", "chart":encoded, "scanner_native_approximate":native_display(c),
                    "max_component_error_upper":str(maximum), "certified_slack":str(epsilon-maximum),
                    "strict_guard_lower_bounds":guards,
                    "certificate":{"kind":"timed_dyadic_chart_v1", "bits":precision, "chart":encoded}}
    return None
