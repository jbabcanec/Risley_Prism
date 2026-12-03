"""Realize phase observations at several rational clock intervals with one motor.

Frequencies are Hz and phases are turns. A band may cross zero, e.g.
(-1/100, 1/100). None proves the specified phase box physically empty.
Only the original optical verifier can decide whether a proposed scanner fits.
"""
from fractions import Fraction as Q
from math import ceil, floor, gcd, lcm
from pathlib import Path
from time import monotonic
import sys


class WindingBudgetExceeded(ArithmeticError):
    """This phase box used its optional time allowance before a decision."""


def _bezout(a, b):
    x, y, u, v = 1, 0, 0, 1
    while b:
        quotient, r = divmod(a, b)
        a, b = b, r
        x, u = u, x-quotient*u
        y, v = v, y-quotient*v
    return a, x, y


def _exact_phases(generators, phases, low, high):
    denominator = lcm(*(g.denominator for g in generators))
    ticks = [int(g*denominator) for g in generators]
    common, phase = 0, Q(0)
    for tick, value in zip(ticks, phases):
        common, x, y = _bezout(common, tick)
        phase = (x*phase + y*value) % 1
    unit = Q(common, denominator)
    winding = ceil(low*unit - phase)
    rate = (phase + winding)/unit
    if rate <= high and all((g*rate-v).denominator == 1 for g,v in zip(generators, phases)):
        return rate
    return None


def phase_box_rate(generators, bands, speed_range, *, milliseconds=None):
    """Return an exact rational representative, including at a closed cap.

    For positive widths and multiple generators, the only search variables
    are integer windings. Eliminate the real motor rate by intersecting
    one-dimensional intervals exactly. No list of all in-range rates is built.
    """
    generators = tuple(map(Q, generators))
    bands = tuple((Q(a), Q(b)) for a,b in bands)
    low, high = map(Q, speed_range)
    if (len(generators) != len(bands) or high < low or
            any(g <= 0 for g in generators) or any(a>b for a,b in bands)):
        raise ValueError("invalid clock generators, phase bands or motor bounds")
    active = [(g,a,b) for g,(a,b) in zip(generators,bands) if b-a < 1]
    if not active:
        return (low+high)/2
    g,a,b = zip(*active)
    if all(l == h for l,h in zip(a,b)):
        return _exact_phases(g, a, low, high)
    if len(g) == 1:
        first, last = ceil(g[0]*low-b[0]), floor(g[0]*high-a[0])
        if first > last:
            return None
        windings = (max(first,min(last,round((g[0]*(low+high)-a[0]-b[0])/2))),)
    else:
        backend_dir = str(Path(__file__).resolve().parents[1] / "total_decision_2026_11_18")
        if backend_dir not in sys.path:
            sys.path.insert(0,backend_dir)
        from decision_backend import _arithmetic
        z3, _ = _arithmetic()
        solver = z3.SolverFor("QF_LIA")
        if milliseconds is not None:
            if milliseconds < 1:
                raise ValueError("the integer solver budget must be positive")
            solver.set(timeout=milliseconds)
        wind = [z3.Int(f"clock_wind_{j}") for j in range(len(g))]
        for j, gj in enumerate(g):
            solver.add(wind[j] >= ceil(gj*low-b[j]), wind[j] <= floor(gj*high-a[j]))
            for i, gi in enumerate(g):
                if i == j:
                    continue
                # (wind[i]+a[i])/gi <= (wind[j]+b[j])/gj
                rhs = gi*b[j]-gj*a[i]
                den = lcm(gi.denominator,gj.denominator,rhs.denominator)
                left, right, edge = int(gj*den), int(gi*den), int(rhs*den)
                common = gcd(left,right)
                solver.add((left//common)*wind[i]-(right//common)*wind[j] <= edge//common)
        status = solver.check()
        if status == z3.unsat:
            return None
        if status != z3.sat:
            if milliseconds is not None and solver.reason_unknown() in ("timeout","canceled"):
                raise WindingBudgetExceeded(solver.reason_unknown())
            raise ArithmeticError(solver.reason_unknown())
        model = solver.model()
        windings = [model[v].as_long() for v in wind]
    left = max(low, max((k+l)/gj for gj,k,l in zip(g,windings,a)))
    right = min(high, min((k+h)/gj for gj,k,h in zip(g,windings,b)))
    if left > right:
        raise ArithmeticError("integer windings failed exact interval replay")
    return (left+right)/2


def centered_phase_rate(generators, bands, speed_range, initial, *, bits=16, milliseconds=None):
    """Refine a feasible rate toward the centers of all of its phase bands.

    Return (rate, lower, upper) for the global minimum fractional half-width
    needed across the bands. The incumbent rate attains at most upper.
    An unbudgeted call closes the interval to 2**(-bits). Budget expiration
    returns the best validated interval and physical rate obtained so far.
    """
    g = tuple(map(Q,generators))
    bands = tuple((Q(a),Q(b)) for a,b in bands)
    low,high = map(Q,speed_range)
    rate = Q(initial)
    if (len(g)!=len(bands) or any(v<=0 for v in g) or not low<=rate<=high
            or type(bits) is not int or bits<1 or milliseconds is not None and milliseconds<1):
        raise ValueError("invalid clock, initial rate or refinement budget")
    centered = [((a+b)/2,(b-a)/2) for a,b in bands]
    if any(abs(gj*rate-m-round(gj*rate-m))>w for gj,(m,w) in zip(g,centered)):
        raise ValueError("the initial frequency must satisfy every closed phase band")

    def fit_windings(f):
        # For this integer assignment the lower lines C-a*s and upper lines
        # D+b*s must all intersect at scale s. Include both hardware limits.
        intervals = [((m+round(gj*f-m))/gj,w/gj) for gj,(m,w) in zip(g,centered)]
        lowers = [(low,Q(0)),*intervals]
        uppers = [(high,Q(0)),*intervals]
        scale = max(((C-D)/(a+b) for C,a in lowers for D,b in uppers if C>D),default=Q(0))
        lo = max(C-a*scale for C,a in lowers)
        hi = min(D+b*scale for D,b in uppers)
        return (lo+hi)/2,scale

    deadline = None if milliseconds is None else monotonic()+milliseconds/1000
    rate,upper = fit_windings(rate)
    lower,tolerance = Q(0),Q(1,2**bits)
    while upper-lower>tolerance:
        scale = tolerance if lower==0 else (upper+lower)/2
        trial = [(m-w*scale,m+w*scale) for m,w in centered]
        budget = None if deadline is None else floor(1000*(deadline-monotonic()))
        if budget is not None and budget < 1:
            break
        try:
            hit = phase_box_rate(g,trial,(low,high),milliseconds=budget)
        except WindingBudgetExceeded:
            break
        if hit is None:
            lower = scale
        else:
            rate,upper = fit_windings(hit)
    return rate,lower,upper
