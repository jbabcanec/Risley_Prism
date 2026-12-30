"""Exact continuum certificate for T_scale_invariant_inverse.md.

Derive fifth-order coefficients from unsquared Snell equations, then prove
a global contraction by outward-rounded INTEGER interval arithmetic.
No hardware samples, fitted observations, or numerical differentiation.
Run from the repository root. Python/SymPy are trusted; this is not Lean.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import factorial, isqrt
from pathlib import Path
import json
import time
import sympy as sp


SCALE = 1 << 70
WEIGHTS = (Q(1), Q(3, 20), Q(3, 10))
PRECONDITIONER = ((Q(204336469, 32307800), 0, 0),
                  (0, Q(1, 3), Q(1, 6)), (0, 0, Q(2, 5)))
DOMAIN = ((Q(3, 10), Q(401, 1000)),
          (Q(-21, 1000), Q(21, 1000)),
          (Q(-61, 1000), Q(61, 1000)))


def ceildiv(a, b):
    return -((-a) // b)


@dataclass(frozen=True)
class Interval:
    """Closed interval [lo/SCALE, hi/SCALE]; every operation encloses."""
    lo: int
    hi: int

    def __post_init__(self):
        assert isinstance(self.lo, int) and isinstance(self.hi, int)
        assert self.lo <= self.hi

    @staticmethod
    def lift(x):
        if isinstance(x, Interval):
            return x
        assert not isinstance(x, float), "No binary floats in proof arithmetic"
        v = Q(x)
        return Interval(v.numerator * SCALE // v.denominator,
                        ceildiv(v.numerator * SCALE, v.denominator))

    def __add__(a, b):
        b = Interval.lift(b)
        return Interval(a.lo + b.lo, a.hi + b.hi)

    __radd__ = __add__

    def __neg__(a):
        return Interval(-a.hi, -a.lo)

    def __sub__(a, b):
        return a + -Interval.lift(b)

    def __rsub__(a, b):
        return Interval.lift(b) + -a

    def __mul__(a, b):
        b = Interval.lift(b)
        products = (a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi)
        return Interval(min(products) // SCALE, ceildiv(max(products), SCALE))

    __rmul__ = __mul__

    def inv(a):
        if a.lo <= 0 <= a.hi:
            raise ZeroDivisionError("Interval includes zero")
        return Interval(SCALE*SCALE // a.hi, ceildiv(SCALE*SCALE, a.lo))

    def __truediv__(a, b):
        return a * Interval.lift(b).inv()

    def __rtruediv__(a, b):
        return Interval.lift(b) * a.inv()

    def __pow__(a, k):
        assert isinstance(k, int)
        if k < 0:
            return (a ** (-k)).inv()
        if k == 0:
            return Interval.lift(1)
        if k == 1:
            return a
        if k == 2:
            ends = (a.lo*a.lo, a.hi*a.hi)
            return Interval(0 if a.lo <= 0 <= a.hi else min(ends) // SCALE,
                            ceildiv(max(ends), SCALE))
        return (a ** (k // 2)) ** 2 * (a if k % 2 else 1)

    def sqrt(a):
        if a.lo < 0:
            raise ValueError("Negative lower square-root bound")
        lo, hi = isqrt(a.lo*SCALE), isqrt(a.hi*SCALE)
        return Interval(lo, hi + int(hi*hi < a.hi*SCALE))

    def magnitude(a):
        return Q(max(abs(a.lo), abs(a.hi)), SCALE)

    def within(a, lo, hi):
        return Q(a.lo, SCALE) >= lo and Q(a.hi, SCALE) <= hi


def derive():
    F, T, r = variables = sp.symbols("F T r", real=True)
    length = 6

    def add(a, b):
        return [sp.expand(x+y) for x, y in zip(a, b)]

    def scale(a, c):
        return [sp.expand(x*c) for x in a]

    def mul(a, b):
        return [sp.expand(sum(a[j]*b[k-j] for j in range(k+1)))
                for k in range(length)]

    def inv(a):
        b = [1/a[0]]
        for k in range(1, length):
            b.append(sp.expand(-sum(a[j]*b[k-j] for j in range(1, k+1))/a[0]))
        return b

    def root1(a):
        assert a[0] == 1
        b = [sp.Integer(1)]
        for k in range(1, length):
            b.append(sp.expand((a[k]-sum(b[j]*b[k-j] for j in range(1, k)))/2))
        return b

    zero = [sp.Integer(0)] * length
    sine, one = zero.copy(), zero.copy()
    sine[1], one[0] = sp.Integer(1), sp.Integer(1)
    w = root1(add(one, scale(mul(sine, sine), -1)))
    k = add(scale(w, T), scale(sine, F+1))
    rho = root1(add(scale(one, 1+T*T), scale(mul(k, k), -1)))
    tangent = mul(add(mul(k, w), scale(mul(rho, sine), -1)),
                  inv(add(mul(rho, w), mul(k, sine))))
    slope = mul(sine, inv(w))
    lam = mul(add(one, scale(mul(slope, tangent), -1)),
              inv(add(one, scale(slope, -T/(F+1)))))
    f = [sp.factor(x) for x in add(tangent, scale(lam, r-T))]

    assert f[0] == r
    assert sp.factor(f[1] - F*((F+1)+(F+2)*T*T-T*r)/(F+1)) == 0
    H = 1+T*T+T*T/(F+1)**2
    C = (1+T*T)*(3*F+4)/2+T*T/(F+1)**2
    assert sp.factor(f[2]-F*(T*C-r*H)) == 0
    normal = {T: 0, r: 0}
    n = F+1
    poly = 3*n**4-5*n**3+7*n*n-5*n+3
    for j, expected in ((1, F), (3, F*(F*F+F+1)/2), (5, F*poly/8)):
        assert sp.factor(f[j].subs(normal)-expected) == 0

    ratio = sp.factor(f[3]/f[1])
    W = sp.factor(f[1]*f[5]/f[3]**2)
    wcore = [sp.factor(sp.diff(W, x)) for x in variables]
    vcore = [sp.factor(sp.diff(f[2], x)-f[2]/2*(sp.diff(f[1], x)/f[1]
             + sp.diff(f[3], x)/f[3])) for x in variables]
    ucore = [sp.factor(int(x == r)+r/2*(sp.diff(f[3], x)/f[3]
             - 3*sp.diff(f[1], x)/f[1])) for x in variables]
    log1 = [sp.factor(sp.diff(f[1], x)/f[1]) for x in variables]
    logr = [sp.factor(sp.diff(ratio, x)/ratio) for x in variables]
    expected = -F*(F+2)*(F*F-F-1)/(2*(F*F+F+1)**3)
    assert sp.factor(wcore[0].subs(normal)-expected) == 0
    assert wcore[0].subs({F: Q(7, 20), T: 0, r: 0}) == Q(32307800, 204336469)
    expressions = [f[1], f[3], *wcore, *vcore, *ucore,
                   f[2], f[5], ratio, W, *log1, *logr]
    return f, expressions


def compile_intervals(expressions):
    """Only self-generated rational expressions; no eval of external input."""
    replacements, output = sp.cse(expressions, symbols=sp.numbered_symbols("z"))
    expressions2 = [v for _, v in replacements] + output
    assert not any(v.atoms(sp.Float) for v in expressions2)
    constants = sorted({c for e in expressions2 for c in e.atoms(sp.Rational)
                        if c.q != 1}, key=str)
    symbols = {v: sp.Symbol(f"C{i}") for i, v in enumerate(constants)}
    code = "def evaluate(F,T,r):\n"
    code += "\n".join(" " + str(k) + " = " + sp.pycode(v.xreplace(symbols))
                       for k, v in replacements)
    code += "\n return [" + ", ".join(sp.pycode(v.xreplace(symbols)) for v in output) + "]"
    namespace = {str(symbols[v]): Interval.lift(Q(int(v.p), int(v.q))) for v in constants}
    exec(code, namespace)
    return namespace["evaluate"]


def check_box(evaluate, box):
    values = evaluate(*box)
    f1, f3 = values[:2]
    core = values[2:11]
    f2, f5, ratio, W = values[11:15]
    vg, ug = (f1*f3).sqrt().inv(), (f3/f1**3).sqrt()
    jac = [core[:3], [v*vg for v in core[3:6]], [v*ug for v in core[6:9]]]
    difference = [[Interval.lift(int(i == j)) - sum(
        PRECONDITIONER[i][k]*jac[k][j] for k in range(3))
        for j in range(3)] for i in range(3)]
    norm = max(sum(difference[i][j].magnitude()*WEIGHTS[j]/WEIGHTS[i]
                   for j in range(3)) for i in range(3))
    U, V = box[2]*ug, f2*vg
    log1 = sum(v.magnitude()*w for v, w in zip(values[15:18], WEIGHTS))
    logr = sum(v.magnitude()*w for v, w in zip(values[18:21], WEIGHTS))
    extras = (f1.within(Q(29, 100), Q(42, 100))
              and f3.within(Q(1, 5), Q(8, 25))
              and f2.magnitude() <= Q(7, 100) and f5.magnitude() <= Q(21, 50)
              and ratio.within(Q(2, 3), Q(4, 5))
              and U.magnitude() <= Q(1, 4) and V.magnitude() <= Q(3, 10)
              and W.magnitude() <= 2 and log1 <= 4 and logr <= 2)
    return norm, extras


def make_root():
    return tuple(Interval(Interval.lift(a).lo, Interval.lift(b).hi) for a, b in DOMAIN)


def split(box, widths):
    axis = max(range(3), key=lambda i: Q(box[i].hi-box[i].lo, widths[i]))
    midpoint = (box[axis].lo+box[axis].hi)//2
    assert box[axis].lo < midpoint < box[axis].hi
    left, right = list(box), list(box)
    left[axis] = Interval(box[axis].lo, midpoint)
    right[axis] = Interval(midpoint, box[axis].hi)
    return tuple(left), tuple(right)


def prove_cover(evaluate):
    root = make_root()
    widths = [b.hi-b.lo for b in root]
    stack, leaves, visited, worst = [(root, "")], [], 0, Q(0)
    while stack:
        if visited >= 20000:
            raise RuntimeError("INCONCLUSIVE: proof budget exhausted; boxes remain")
        box, path = stack.pop()
        visited += 1
        try:
            norm, extras = check_box(evaluate, box)
        except (ValueError, ZeroDivisionError):
            norm, extras = Q(1000), False
        if norm < Q(9, 10) and extras:
            leaves.append({"path": path, "norm_upper": str(norm)})
            worst = max(worst, norm)
        else:
            if len(path) >= 24:
                raise RuntimeError(f"INCONCLUSIVE: depth exhausted at {path}, norm={norm}")
            left, right = split(box, widths)
            stack.extend(((right, path+"1"), (left, path+"0")))
    return leaves, visited, worst


def replay_cover(evaluate, leaves):
    """Reconstruct cells, check each bound, and check COMPLETE tree coverage."""
    paths = sorted(leaf["path"] for leaf in leaves)
    assert len(set(paths)) == len(paths)
    assert all(not b.startswith(a) for a, b in zip(paths, paths[1:]))
    assert sum(Q(1, 2**len(p)) for p in paths) == 1
    root = make_root()
    widths = [b.hi-b.lo for b in root]
    worst = Q(0)
    for leaf in leaves:
        box = root
        for bit in leaf["path"]:
            assert bit in "01"
            box = split(box, widths)[int(bit)]
        norm, extras = check_box(evaluate, box)
        assert extras and norm < Q(9, 10) and norm == Q(leaf["norm_upper"])
        worst = max(worst, norm)
    return worst


def elementary_checks():
    # Basic sign-sensitive arithmetic checks, additional to the interval proof.
    for a in (Q(-7, 3), Q(-1, 7), Q(0), Q(2, 9), Q(31, 100)):
        ia = Interval.lift(a)
        assert Q(ia.lo, SCALE) <= a <= Q(ia.hi, SCALE)
        for b in (Q(-2, 3), Q(1, 9), Q(5, 7)):
            ib = Interval.lift(b)
            for enclosed, exact in ((ia+ib, a+b), (ia*ib, a*b), (ia/ib, a/b)):
                assert Q(enclosed.lo, SCALE) <= exact <= Q(enclosed.hi, SCALE)
    for a in (Q(0), Q(1, 3), Q(2), Q(1178)):
        root = Interval.lift(a).sqrt()
        assert Q(root.lo, SCALE)**2 <= a <= Q(root.hi, SCALE)**2
    # Full R5 family fits the invariant rectangle at the all-upstream-flat slice.
    tangent = Q(20005, 1000000)
    assert tangent*tangent*(1-Q(1, 50)**2) > Q(1, 50)**2
    assert (Q(7, 5)**2+(Q(7, 5)**2-1)*tangent**2) < Q(1401, 1000)**2
    q_position = 1+36*tangent+9*tangent/Q(13, 10)
    assert tangent+q_position/50 < Q(61, 1000)
    # Small coefficient perturbation forces a nonzero, same-sign competing wedge.
    amax = Q(31, 100)
    assert amax**2/(1000*Q(29, 2)) < Q(1, 10000)
    assert Q(9999, 10001)*Q(5, 6) > Q(81, 100)
    assert Q(1, 1000) < Q(1, 4)*10*Q(9, 10)**3
    # Bounds along a coefficient segment (not an optical-parameter segment).
    assert Q(2)*Q(5, 4)/Q(3, 4)**2 < 5
    assert Q(1, 4)**2*Q(5, 4)/Q(3, 4)**3 < Q(1, 2)**2
    assert Q(3, 10)/Q(3, 4) < Q(1, 2)
    assert Q(4, 5)*amax**2 < Q(1, 3)**2
    assert Q(10, 29)*amax**4+amax**2+Q(21, 100) < Q(1, 3)
    assert (Q(2, 87)+Q(3, 58))*amax**2+Q(1, 40) < Q(1, 25)
    assert amax/Q(12)+amax**2/Q(58)+Q(1, 40) < Q(1, 16)
    assert PRECONDITIONER[0][0]/3 < Q(9, 4)
    assert (Q(1, 48)+Q(1, 150))/WEIGHTS[1]*amax**2 < Q(9, 4)
    assert Q(2, 125)/WEIGHTS[2]*amax**2 < Q(9, 4)
    # Conversion from weighted invariant error to native coordinates.
    assert (Q(1, 20)+amax**2/Q(29)) < Q(1, 10)
    assert Q(1, 10)+amax**2*Q(2, 29) < Q(11, 100)
    assert 200*(Q(225, 2)+Q(11, 100)*amax**2) < 22600
    assert amax*(Q(45, 2)+Q(1, 10)*amax**2) < 7
    nmin = Q(1299, 1000)
    assert nmin**2 < 1+Q(3, 10)*Q(23, 10)/(1+Q(21, 1000)**2)
    assert Q(1401, 1000)/nmin < Q(11, 10)
    assert Q(21, 1000)*Q(401, 1000)*Q(2401, 1000)/nmin < Q(1, 50)
    assert (Q(11, 10)+Q(1, 50)*WEIGHTS[1])*Q(45, 2) < 25
    assert 60*WEIGHTS[1]*Q(45, 2) < 203
    assert 60**2/(1-amax**2) < 64**2  # pi > 3 suffices.
    assert Q(82, 1000)*22600+200*(WEIGHTS[1]+WEIGHTS[2])*Q(45, 2) < 3900
    # Holomorphic one-prism continuation on |u| <= 2.
    smax, wmin, mmax = Q(31, 50), Q(39, 50), Q(4, 5)
    assert 1-smax**2 > wmin**2 and smax/wmin < mmax
    assert Q(3, 4) > Q(43, 50)**2
    root_change = Q(27, 200)
    assert Q(1, 4)/(1+Q(43, 50)) < root_change
    assert Q(21, 1000)+mmax*(Q(401, 1000)+root_change) < Q(1, 2)
    assert mmax*Q(1, 2)/Q(43, 50) < Q(1, 2)
    assert Q(1, 2)/Q(43, 50) < Q(3, 5)
    assert Q(21, 1000)/Q(13, 10) < Q(17, 1000)
    assert (1+mmax*Q(3, 5))/(1-mmax*Q(17, 1000)) < Q(151, 100)
    assert 200*Q(3, 5)+200*Q(82, 1000)*Q(151, 100) < 150
    return {"R5_Q_upper": str(q_position), "all_exact_inequalities": True}


def coefficient_budget(degree=48, value_error=Q(5, 10**21)):
    """Pairwise coefficient error from N+1 normalized response values.

    Each response has modulus <150 on |u|<=2. Its difference has Chebyshev
    coefficients bounded by 600*3^-k. Error is deterministic, per node.
    """
    x = sp.Symbol("x")
    budgets = {}
    for j in (0, 1, 2, 3, 5):
        # Sum_{k>N} k^j x^k, exactly, via (x d/dx)^j.
        tail_expr = x**(degree+1)/(1-x)
        for _ in range(j):
            tail_expr = sp.factor(x*sp.diff(tail_expr, x))
        tail = Q(tail_expr.subs(x, sp.Rational(1, 3)))
        geometric = Q(1, 2*3**degree)
        remainder = Q(600, factorial(j))*(tail+degree**j*geometric)
        gain = Q(2, factorial(j))*sum(k**j for k in range(degree+1))
        budgets[str(j)] = {"gain": str(gain), "tail": str(remainder),
                           "total": str(gain*value_error+remainder)}
    E = max(Q(b["total"]) for b in budgets.values())
    a0 = Q(1, 10)
    assert E <= a0**3/1000
    native = 23000*E/(Q(9, 10)*a0)**5
    assert native < Q(1, 1000)
    return {"degree": degree, "states": degree+1, "pairwise_value_error": str(value_error),
            "coefficient_bounds": budgets, "E": str(E), "truth_wedge_sine_floor": str(a0),
            "native_coordinate_error_upper": str(native),
            "native_error_approx_display_only": float(native),
            "scope": "Last-prism normalized response values; NOT timestamps or raw scan noise"}


def main():
    started = time.perf_counter()
    arithmetic = elementary_checks()
    f, expressions = derive()
    evaluate = compile_intervals(expressions)
    leaves, visited, worst = prove_cover(evaluate)
    assert replay_cover(evaluate, leaves) == worst
    budget = coefficient_budget()
    result = {"status": "PROVED", "interval_scale": SCALE,
              "domain": [[str(v) for v in pair] for pair in DOMAIN],
              "weights": list(map(str, WEIGHTS)),
              "preconditioner": [list(map(str, row)) for row in PRECONDITIONER],
              "contraction_upper": str(worst), "declared_contraction": "9/10",
              "contraction_approx_display_only": float(worst),
              "visited": visited, "leaves": len(leaves), "coverage_replayed": True,
              "coefficients": list(map(str, f)), "arithmetic": arithmetic,
              "finite_value_budget": budget, "certificate": leaves,
              "seconds_display_only": time.perf_counter()-started,
              "scope": "Whole reduced last-prism rectangle; not full P3 inversion or Lean"}
    path = Path("experiments/results/p3_broad_2026_09_29/scale_invariant_inverse.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "visited", "leaves",
          "contraction_approx_display_only", "coverage_replayed", "seconds_display_only")}, indent=2))
    print("Finite-value native bound (display only):", float(Q(budget["native_coordinate_error_upper"])))
    print(path)


if __name__ == "__main__":
    main()
