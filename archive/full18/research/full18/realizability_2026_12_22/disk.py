"""Construct any finite ordered pattern in the centered 78 mm disk.

Use python -B disk.py to check the *whole* disk theorem's constants.
API: build(points, epsilon_mm) -> Program, replay(points, epsilon_mm, program).
Use integers, decimal strings or fractions, never floats. Output times are
rational seconds, slopes are tangents. No measured scans or fitting are used.
The deadline printed by the theorem is sufficient only. There is no NO
verdict for arbitrary scans here. See Wedge_Solvability.tex.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "risley_lattice"))
from validated_arithmetic import DyadicContext

LO, HI = F(".3168"), F(".317")
V = F(7, 2)
HALF = F(1, 2)


@dataclass(frozen=True)
class Program:
    # Fixed geometry in all programs: axial centered launch, n=1.55 in
    # all slots, 3 mm thicknesses, gap 0.5 mm, d=200 mm, zero phases.
    last_slope: F
    period_turns: int
    times: tuple[F, ...]
    bits: int

    @property
    def speeds(self):
        return (F(0), V, V / self.period_turns)

    @property
    def slopes(self):
        return (F(0), F(".30"), self.last_slope)


def _require(ok):
    if not ok:
        raise ArithmeticError("disk inequality failed")


def _base(ctx, w, delta):
    """Ray for second phase zero, third phase delta (turns)."""
    f = ctx.interval
    n, u = f(F("1.55")), f(F(".30"))
    nu = n*n-1
    # Centered normal incidence through a flat first element.
    k = nu/(n+(n*n-(1+u*u)*nu).sqrt())
    q = k*u
    p = q*HALF/(n-k)
    h = (n*n-q*q).sqrt()
    s, c = ctx.sincos_turns(delta)
    ux, uy = w*c, w*s
    P = h-ux*q
    R = (P*P-nu*(1+w*w)).sqrt()
    kick = nu/(P+R)
    z = h-kick
    length = (3+ux*p)*h/P
    _require(min(P.lo, R.lo, z.lo, length.lo, (203-length).lo) > 0)
    return p+length*q/h+(203-length)*(q+kick*ux)/z, (203-length)*kick*uy/z


def _rotate(ctx, pair, turns):
    x, y = pair
    s, c = ctx.sincos_turns(turns)
    return c*x-s*y, s*x+c*y


def check_constants():
    # Momentum and travel estimates hold for every orientation, including
    # intermediate shaft positions. Values on the left are upper bounds.
    n, u, w, q, z, C = map(F, ("1.55", ".30", ".32", ".18", ".92", ".64"))
    nu = n*n-1
    _require(5*(1-w*w)**2 > 4)  # w < tan(18 degrees)
    _require(2*n*F(".60") > nu+(1+u*u)*F(".60")**2)
    _require(u*F(".60") == q and n > F(".60"))
    _require(q*q+F(".98")**2 < 1 and HALF*q/F(".98") < F(".1"))
    _require(n*n-q*q > F("1.539")**2)
    _require(2*(F("1.539")-w*q)*C > nu+(1+w*w)*C*C)
    _require(q+w*C < F(".39") and F(".39")**2+z*z < 1)
    _require(F("1.5") > C)
    _require(q/F("1.5") <= F(".12") and 1-w*F(".12") > F(".96"))
    _require(0 < 3-w/10 and (3+w/10)/F(".96") < F("3.2"))
    R = z-w*F(".39")
    Y = C*w+w*C*q*w/R
    L = (F(".12")+F(".39")/z)*(w/10+F("3.2")*F(".12")*w)/F(".96")+203*Y/z**3
    _require(L < 58 and 58*F(22, 7) < 200)
    ctx = DyadicContext(96)
    low, high = _base(ctx, ctx.interval(LO), HALF)[0], _base(ctx, ctx.interval(HI), HALF)[0]
    align = _base(ctx, ctx.interval(LO, HI), F(0))[0]
    _require(low.lower > 0 and high.upper < 0 and align.lower > 78)
    print("Anti-aligned opposite signs, aligned > 78 mm, derivative < 58 mm/rad.")
    print("Enclosures (display only):",float(low.lower),float(high.upper),float(align.lower),float(L))


def _input(points, epsilon):
    def exact(x):
        if type(x) not in (int, str, F):
            raise TypeError("expected rational coordinates and tolerance")
        return F(x)
    pts = tuple((exact(x), exact(y)) for x, y in points)
    eps = exact(epsilon)
    if eps <= 0 or any(x*x+y*y > 78**2 for x,y in pts):
        raise ValueError("outside the sufficient disk theorem, no infeasibility conclusion")
    return pts, eps


def _wedge(ctx, steps):
    a, b = LO, HI
    for _ in range(steps):
        w = (a+b)/2
        x = _base(ctx, ctx.interval(w), HALF)[0]
        if x.lo > 0:
            a = w
        elif x.hi < 0:
            b = w
        else:
            return w
    return (a+b)/2


def _phase(ctx, w, target, steps):
    x, y = target
    r2 = x*x + y*y
    a, b = F(0), HALF
    # No monotonicity needed. The bracket is for the sign of radius^2-r^2.
    for _ in range(steps):
        d = (a+b)/2
        p, q = _base(ctx, w, d)
        diff = p*p+q*q-r2
        if diff.lo > 0:
            a = d
        elif diff.hi < 0:
            b = d
        else:
            a = b = d
            break
    d = (a+b)/2
    point = _base(ctx, w, d)
    # Refine the global rotation by nearest angular grid point. The objective
    # is one sinusoid. At a tie both maximizers are equally near.
    def score(t):
        px, py = _rotate(ctx, point, t)
        return (x*px+y*py).midpoint
    t = F(0)
    for j in range(2, steps+2):
        h = F(1, 2**j)
        choices = (t-h,t,t+h,t+2*h) if j == 2 else (t-h,t,t+h)
        t = max(choices, key=score)
    return t % 1, d


def replay(points, epsilon_mm, program):
    pts, eps = _input(points, epsilon_mm)
    if not isinstance(program, Program):
        return False
    w, D, ts = program.last_slope, program.period_turns, program.times
    if (type(w) is not F or not LO <= w <= HI or type(D) is not int or
            D < 1 or D != ceil(200/eps) or len(ts) != len(pts) or
            type(program.bits) is not int or program.bits < 32):
        return False
    ctx = DyadicContext(program.bits)
    for i, (t,(x,y)) in enumerate(zip(ts,pts)):
        if type(t) is not F or not i*D <= V*t < (i+1)*D:
            return False
        a, b = V*t, V*t/D
        px, py = _rotate(ctx, _base(ctx,ctx.interval(w), b-a), a)
        if ((px-x)*(px-x)+(py-y)*(py-y)).upper >= eps*eps:
            return False
    return True


def build(points, epsilon_mm):
    pts, eps = _input(points, epsilon_mm)
    D = ceil(200/eps)
    steps = max(16, D.bit_length()+6)
    while True:
        ctx = DyadicContext(2*steps+48)
        w = _wedge(ctx, steps)
        ts = []
        for i, target in enumerate(pts):
            a, d = _phase(ctx, ctx.interval(w), target, steps)
            residue = round(D*(a+d)-a) % D
            ts.append((i*D+a+residue)/V)
        result = Program(w, D, tuple(ts), ctx.bits)
        if replay(pts, eps, result):
            return result
        steps *= 2


if __name__ == "__main__":
    check_constants()
