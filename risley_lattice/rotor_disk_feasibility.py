"""Exact two-dimensional rotor-fiber feasibility and short certificates.

Input rows mean ax*x + ay*y <= b, intersected with x*x+y*y <= radius2.
All coefficients must be rational. This module performs no optical evaluation
and does not replace algebraic native angle caps with rational approximations.
It is a fixed-speed primitive; upstream optical arguments remain unknown.
"""
from fractions import Fraction as F


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError("Exact int/Fraction coefficients required")
    return F(value)


def _rows(rows):
    result = []
    for row in rows:
        if len(row) != 3:
            raise ValueError("Every row must be (ax, ay, b)")
        result.append(tuple(_q(x) for x in row))
    return tuple(result)


def _dot(a, p):
    return a[0]*p[0]+a[1]*p[1]


def _det(a, b):
    return a[0]*b[1]-a[1]*b[0]


def _combine(rows, multipliers):
    return tuple(sum((w*rows[i][j] for i, w in multipliers), F(0))
                 for j in range(3))


def verify_certificate(rows, radius2, certificate):
    """Independent acceptance: no rerun of the search or numerical tolerance.

    Feasibility is witnessed by a point. Infeasibility is witnessed by a
    nonnegative sum of original rows: either 0 <= a negative number, or a
    halfplane strictly separated from the disk by Cauchy--Schwarz.
    """
    rows, radius2 = _rows(rows), _q(radius2)
    if radius2 < 0:
        raise ValueError("Nonnegative squared disk radius required")
    try:
        kind = certificate['kind']
        if kind == 'feasible':
            p = tuple(_q(v) for v in certificate['point'])
            return (len(p) == 2 and _dot(p, p) <= radius2
                    and all(_dot(a, p) <= a[2] for a in rows))
        if kind not in ('halfplane_exclusion', 'disk_exclusion'):
            return False
        multipliers = tuple((i, _q(w)) for i, w in certificate['multipliers'])
        if (not multipliers or len({i for i, _ in multipliers}) != len(multipliers)
                or any(isinstance(i, bool) or not isinstance(i, int)
                       or not 0 <= i < len(rows) or w < 0 for i, w in multipliers)):
            return False
        a, b, c = _combine(rows, multipliers)
        if c >= 0:
            return False
        if kind == 'halfplane_exclusion':
            return a == 0 and b == 0
        return c*c > radius2*(a*a+b*b)
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def _sparse(weights):
    return tuple((i, w) for i, w in sorted(weights.items()) if w)


def _projection_multipliers(rows, point, active):
    """Solve p + sum lambda_i*n_i = 0 on the last active face(s)."""
    if point == (0, 0):
        return ()
    if len(active) == 1:
        i = active[0]
        a = rows[i]
        answer = ((i, -a[2]/_dot(a, a)),)
    else:
        i, j = active
        a, b = rows[i], rows[j]
        d = _det(a, b)
        if not d:
            raise ArithmeticError("Dependent projection supports")
        answer = ((i, -_det(point, b)/d), (j, -_det(a, point)/d))
    answer = tuple((i, w) for i, w in answer if w)
    if any(w < 0 for _, w in answer):
        raise ArithmeticError("Projection support has negative multiplier")
    aa, bb, cc = _combine(rows, answer)
    if (aa, bb) != (-point[0], -point[1]) or cc != -_dot(point, point):
        raise ArithmeticError("Projection dual identity failed")
    return answer


def solve_disk(rows, radius2):
    """Decide a rational halfplane/disk intersection using exact arithmetic.

    Incremental Euclidean projection costs O(m^2) rational operations in the
    worst case. It has no general-position assumption; zero/parallel/redundant
    rows, equality/tangent intersections and radius zero are retained.
    An empty halfplane intersection needs at most three original rows; a disk
    separation needs at most two. Feasible outputs include a rational point.
    """
    rows, radius2 = _rows(rows), _q(radius2)
    if radius2 < 0:
        raise ValueError("Nonnegative squared disk radius required")
    point, active = (F(0), F(0)), ()
    row_checks, boundary_updates = 0, 0

    def finish(certificate):
        if not verify_certificate(rows, radius2, certificate):
            raise ArithmeticError("Independent certificate rejection")
        return dict(certificate=certificate,
                    feasible=certificate['kind'] == 'feasible',
                    row_checks=row_checks, boundary_updates=boundary_updates,
                    input_rows=len(rows), exact_rational=True,
                    optical_record_evaluations=0,
                    full18_recovery_supplied=False)

    for i, a in enumerate(rows):
        row_checks += 1
        if _dot(a, point) <= a[2]:
            continue
        norm2 = _dot(a, a)
        if norm2 == 0:
            return finish(dict(kind='halfplane_exclusion', multipliers=((i, F(1)),)))
        boundary_updates += 1
        foot = (a[2]*a[0]/norm2, a[2]*a[1]/norm2)
        tangent = (-a[1], a[0])
        lower = upper = None
        lower_row = upper_row = None
        for j in range(i):
            row_checks += 1
            b = rows[j]
            alpha, beta = _dot(b, tangent), b[2]-_dot(b, foot)
            if alpha == 0:
                if beta < 0:
                    factor = _dot(b, a)/norm2
                    weights = _sparse({j: F(1), i: -factor})
                    return finish(dict(kind='halfplane_exclusion', multipliers=weights))
                continue
            t = beta/alpha
            if alpha > 0 and (upper is None or t < upper):
                upper, upper_row = t, j
            if alpha < 0 and (lower is None or t > lower):
                lower, lower_row = t, j
            if lower is not None and upper is not None and lower > upper:
                bl, bu = rows[lower_row], rows[upper_row]
                wl, wu = _dot(bu, tangent), -_dot(bl, tangent)
                total = (wl*bl[0]+wu*bu[0], wl*bl[1]+wu*bu[1])
                wi = -_dot(total, a)/norm2
                weights = _sparse({lower_row: wl, upper_row: wu, i: wi})
                return finish(dict(kind='halfplane_exclusion', multipliers=weights))
        t, support = F(0), None
        if lower is not None and lower > 0:
            t, support = lower, lower_row
        elif upper is not None and upper < 0:
            t, support = upper, upper_row
        point = (foot[0]+t*tangent[0], foot[1]+t*tangent[1])
        active = (i,) if support is None else (i, support)

    if _dot(point, point) <= radius2:
        return finish(dict(kind='feasible', point=point, active_rows=active))
    return finish(dict(kind='disk_exclusion',
                       multipliers=_projection_multipliers(rows, point, active)))


def rational_rotor_rows(rectangles, half_tangent, *, phase_tangent, sign=1):
    """Pull rational normal rectangles back by an exact common grid rotor.

    rectangle[k] = ((xlo,xhi),(ylo,yhi)); half_tangent = tan(omega/2).
    Two rows impose |y| <= phase_tangent*sign*x. The disk is separate.
    Rational phase_tangent describes its stated sector, NOT the exact native
    18-degree cap unless an independently justified enclosure is intended.
    The caller retains speed priors and all upstream optical dependencies.
    """
    h, slope = _q(half_tangent), _q(phase_tangent)
    if sign not in (-1, 1) or isinstance(sign, bool) or slope <= 0:
        raise ValueError("Positive sector tangent and sign +/-1 required")
    den = 1+h*h
    step = ((1-h*h)/den, 2*h/den)
    rotor = (F(1), F(0))
    result = [(-slope*sign, F(1), F(0)), (-slope*sign, F(-1), F(0))]
    for rectangle in rectangles:
        if len(rectangle) != 2 or any(len(pair) != 2 for pair in rectangle):
            raise ValueError("Expected two coordinate intervals")
        (xl, xu), (yl, yu) = [tuple(_q(v) for v in pair) for pair in rectangle]
        if xl > xu or yl > yu:
            raise ValueError("Unordered rectangle")
        c, s = rotor
        result.extend(((c, -s, xu), (-c, s, -xl), (s, c, yu), (-s, -c, -yl)))
        rotor = (rotor[0]*step[0]-rotor[1]*step[1],
                 rotor[0]*step[1]+rotor[1]*step[0])
    return tuple(result)
