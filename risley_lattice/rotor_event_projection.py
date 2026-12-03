"""Finite exact event sweep for rational unit-normal rotor fibers.

This is a bounded algebra control/projection primitive, not a full optical
inverse. Native algebraic rectangle/cap inputs need a further coefficient-field
implementation. All accepted rational fixtures retain exact root/event points.
"""
from fractions import Fraction as F
from itertools import combinations
import math
import sympy as S


def _q(x):
    if isinstance(x, bool) or not isinstance(x, (int, F)):
        raise TypeError('Exact int/Fraction input required')
    return S.Rational(x.numerator, x.denominator) if isinstance(x, F) else S.Integer(x)


def _sign(x):
    return 1 if x > 0 else -1 if x < 0 else 0


def project_speed(rows, radius2, lower, upper, *, max_rows=24,
                  max_degree=512, max_sample_index=200):
    """Rows are (sample_index, cos(beta), sin(beta), rhs), unit normals.

    The normal is (cos(beta-k*omega),sin(beta-k*omega)); h=tan(omega/2).
    The returned point/open-cell strata exactly partition [lower,upper].
    Polynomial root isolation and gcd/Sturm signs classify algebraic events.
    Limits are explicit construction budgets; exhaustion raises, never excludes.
    """
    if len(rows) > max_rows:
        raise RuntimeError('Event row budget exhausted; projection unresolved')
    r2, lo, hi = _q(radius2), _q(lower), _q(upper)
    if r2 < 0 or lo >= hi:
        raise ValueError('Nonnegative radius and ordered interval required')
    h = S.symbols('h', real=True)
    parsed, rotations = [], {}
    for k, cb, sb, rhs in rows:
        if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= max_sample_index:
            raise ValueError('Invalid or over-budget sample index')
        cb, sb, rhs = _q(cb), _q(sb), _q(rhs)
        if cb*cb+sb*sb != 1:
            raise ValueError('Event formulas require unit normals')
        if k not in rotations:
            c = sum((-1)**j*math.comb(2*k, 2*j)*h**(2*j) for j in range(k+1))/(1+h*h)**k
            s = sum((-1)**j*math.comb(2*k, 2*j+1)*h**(2*j+1) for j in range(k))/(1+h*h)**k
            rotations[k] = (c, s)
        c, s = rotations[k]
        parsed.append((cb*c+sb*s, sb*c-cb*s, rhs))
    polys = {}

    def add(key, expr):
        num, den = S.cancel(expr).as_numer_denom()
        den = S.Poly(den, h)
        # All denominators are products of positive 1+h^2 and constants.
        if den.eval(0) < 0:
            num = -num
            den = -den
        if den.eval(0) <= 0 or den.count_roots(-S.oo, S.oo):
            raise ArithmeticError('Unexpected denominator; no sign assertion made')
        polys[key] = S.Poly(num, h)

    def dot(a, b):
        return a[0]*b[0]+a[1]*b[1]

    def det(a, b):
        return a[0]*b[1]-a[1]*b[0]

    for i, j in combinations(range(len(parsed)), 2):
        a, b = parsed[i], parsed[j]
        d, rho = det(a, b), dot(a, b)
        add(('D', i, j), d)
        add(('O', i, j), rho+1)  # Zeros are a subset of D's zeros.
        add(('L', i, j), rho*b[2]-a[2])
        add(('L', j, i), rho*a[2]-b[2])
        add(('C', i, j), a[2]**2+b[2]**2-2*a[2]*b[2]*rho-r2*d*d)
    for i, j, k in combinations(range(len(parsed)), 3):
        a, b, c = parsed[i], parsed[j], parsed[k]
        add(('T', i, j, k), a[2]*det(b, c)-b[2]*det(a, c)+c[2]*det(a, b))
    whole = S.Poly(1, h)
    unique = {}
    for poly in polys.values():
        if not poly.is_zero and poly.degree() > 0:
            canonical = poly.monic().sqf_part()
            unique[tuple(canonical.all_coeffs())] = canonical
    for poly in unique.values():
        common = S.gcd(whole, poly)
        if whole.degree()+poly.degree()-common.degree() > max_degree:
            raise RuntimeError('Event polynomial degree budget exhausted; projection unresolved')
        whole = S.exquo(whole, common)*poly
    whole = whole.monic()
    isolated = whole.intervals(inf=lo, sup=hi, eps=S.Rational(1, 10**10))
    root_boxes = [(a, b) for (a, b), mult in isolated]
    if any(mult != 1 for _, mult in isolated):
        raise ArithmeticError('Event product was not squarefree')
    for a, b in root_boxes:
        if a != b and (whole.eval(a) == 0 or whole.eval(b) == 0):
            raise ArithmeticError('Non-strict algebraic isolation endpoint')
    gcd_cache = {}

    def signs_at(box):
        a, b = box
        values = {}
        for key, poly in polys.items():
            if poly.is_zero:
                values[key] = 0
            elif a == b:
                values[key] = _sign(poly.eval(a))
            else:
                if key not in gcd_cache:
                    gcd_cache[key] = S.gcd(whole, poly)
                gcd = gcd_cache[key]
                vanishes = gcd.degree() > 0 and gcd.count_roots(a, b) > 0
                values[key] = 0 if vanishes else _sign(poly.eval((a+b)/2))
        return values

    def feasible(box):
        signs = signs_at(box)
        for a in parsed:
            if a[2] < 0 and a[2]*a[2] > r2:
                return False
        for i, j in combinations(range(len(parsed)), 2):
            if signs['D', i, j] == 0:
                if signs['O', i, j] == 0 and parsed[i][2]+parsed[j][2] < 0:
                    return False
            elif (signs['L', i, j] >= 0 and signs['L', j, i] >= 0
                  and signs['C', i, j] > 0):
                return False
        for i, j, k in combinations(range(len(parsed)), 3):
            ls = (signs['D', j, k], -signs['D', i, k], signs['D', i, j])
            ts = signs['T', i, j, k]
            if (all(v >= 0 for v in ls) and ts < 0) or (all(v <= 0 for v in ls) and ts > 0):
                return False
        return True

    def encode(box):
        return dict(lower=str(box[0]), upper=str(box[1]), rational=box[0] == box[1])

    # Rational endpoints need explicit classification even if not event roots.
    points = [(lo, lo)] + [box for box in root_boxes if box != (lo, lo) and box != (hi, hi)] + [(hi, hi)]
    strata = []
    for i, box in enumerate(points):
        strata.append(dict(kind='point', location=encode(box), feasible=feasible(box)))
        if i+1 < len(points):
            next_box = points[i+1]
            sample = (box[1]+next_box[0])/2
            if whole.eval(sample) == 0:
                raise ArithmeticError('Cell sample is an event; projection unresolved')
            strata.append(dict(kind='open_interval', left=encode(box), right=encode(next_box),
                               sample=str(sample), feasible=feasible((sample, sample))))
    return dict(strata=strata, event_root_count=len(root_boxes),
                event_polynomial_count=len(unique), squarefree_product_degree=int(whole.degree()),
                event_product_coefficients=[str(c) for c in whole.all_coeffs()],
                exact_rational_coefficient_projection=True, optical_evaluations=0,
                native_algebraic_coefficient_projection_implemented=False,
                full18_recovery_supplied=False)
