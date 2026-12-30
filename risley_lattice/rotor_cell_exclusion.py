"""Exact short rotor certificates over a continuous speed/parameter cell.

A row (k,c,s,b) means Rot(-k*omega)(c,s) dot z <= b, where
h=tan(omega/2), ||z||^2 <= radius2. b is an outward upper bound valid
throughout the supplied upstream cell. No optical enclosure is generated
here. An accepted certificate excludes that whole outer problem; failure
is unresolved. Native algebraic caps must have justified outer bounds.
"""
from fractions import Fraction as F
from math import isqrt

from .rotor_disk_feasibility import solve_disk


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError('Exact int/Fraction input required')
    return F(value)


def _inputs(rows, radius2, interval):
    radius2 = _q(radius2)
    if radius2 < 0 or len(interval) != 2:
        raise ValueError('Nonnegative squared radius and two speed endpoints required')
    lo, hi = map(_q, interval)
    if lo > hi:
        raise ValueError('Reversed speed interval')
    parsed = []
    for k, c, s, b in rows:
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError('Nonnegative integer sample index required')
        parsed.append((k, _q(c), _q(s), _q(b)))
    return tuple(parsed), radius2, (lo, hi)


def _multipliers(weights, row_count):
    weights = tuple((i, _q(w)) for i, w in weights)
    if (not weights or len({i for i, _ in weights}) != len(weights)
            or any(isinstance(i, bool) or not isinstance(i, int)
                   or not 0 <= i < row_count or w < 0 for i, w in weights)
            or not any(w > 0 for _, w in weights)):
        raise ValueError('Distinct valid row indices and nonnegative nonzero weights required')
    return tuple((i, w) for i, w in weights if w)


def _multiply(a, b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def _rotation(k, h):
    """Exact counterclockwise k*omega rotation, including negative k."""
    den = 1+h*h
    base = ((1-h*h)/den, 2*h/den)
    if k < 0:
        base = (base[0], -base[1])
        k = -k
    value = (F(1), F(0))
    while k:
        if k & 1:
            value = _multiply(value, base)
        base = _multiply(base, base)
        k >>= 1
    return value


def rows_at(rows, half_tangent):
    """Instantiate supplied normal constraints, never screen observations."""
    rows, _, _ = _inputs(rows, 0, (half_tangent, half_tangent))
    h = _q(half_tangent)
    rotations = {k: _rotation(k, h) for k in {row[0] for row in rows}}
    return tuple((c*rotations[k][0]+s*rotations[k][1],
                  s*rotations[k][0]-c*rotations[k][1], b)
                 for k, c, s, b in rows)


def _norm_enclosure(rows, interval, weights):
    lo, hi = interval
    midpoint, halfwidth = (lo+hi)/2, (hi-lo)/2
    # The norm of a combined normal is unchanged by a common rotation.
    # Choose an exact weighted median reference to minimize its derivative
    # bound; only differences of sample indices matter.
    def cost(reference):
        return sum((w*(abs(rows[i][1])+abs(rows[i][2]))
                    * abs(rows[i][0]-reference) for i, w in weights), F(0))
    reference = min((rows[i][0] for i, _ in weights), key=lambda k: (cost(k), k))
    minimum_abs_h = F(0) if lo <= 0 <= hi else min(abs(lo), abs(hi))
    derivative_bound = 2*cost(reference)/(1+minimum_abs_h**2)
    error = derivative_bound*halfwidth
    vx = vy = F(0)
    for i, w in weights:
        k, c, s, _ = rows[i]
        rc, rs = _rotation(k-reference, midpoint)
        vx += w*(c*rc+s*rs)
        vy += w*(s*rc-c*rs)
    squared_upper = (abs(vx)+error)**2+(abs(vy)+error)**2
    return dict(reference_index=reference, midpoint_normal=(vx, vy),
                component_error=error, derivative_bound=derivative_bound,
                squared_norm_upper=squared_upper)


def _sqrt_upper(q, bits):
    if isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits <= 4096:
        raise ValueError('Integer square-root precision from 1 to 4096 required')
    scale = 1 << bits
    numerator = q.numerator*scale*scale
    root = isqrt(numerator//q.denominator)
    if root*root*q.denominator < numerator:
        root += 1
    return F(root, scale)


def supported_rhs_cut(rows, radius2, interval, multipliers, *, sqrt_bits=80):
    """Necessary inequality sum(lambda_i*b_i) >= lower for every speed.

    The directions and disk define the cut. It remains valid if each RHS
    is an unknown function b_i(p) of shared upstream parameters. Substituting
    such functions requires independently proving their relation to the
    actual optical constraint. The supplied row RHS values are not used.
    """
    rows, radius2, interval = _inputs(rows, radius2, interval)
    weights = _multipliers(multipliers, len(rows))
    enclosure = _norm_enclosure(rows, interval, weights)
    gamma = _sqrt_upper(radius2*enclosure['squared_norm_upper'], sqrt_bits)
    return dict(multipliers=weights, lower=-gamma, norm_enclosure=enclosure,
                continuous_speed_interval=interval,
                optical_record_evaluations=0, full18_recovery_supplied=False)


def verify_cell_exclusion(rows, radius2, interval, certificate):
    """Check a proposed nonnegative sum, independently of midpoint search.

    Reconstruct every enclosure from the original inputs and weights. No
    reported center, margin, normal bound, or optimization status is trusted.
    """
    rows, radius2, interval = _inputs(rows, radius2, interval)
    try:
        if certificate['kind'] != 'rotor_cell_exclusion':
            return False
        weights = _multipliers(certificate['multipliers'], len(rows))
        rhs_upper = sum((w*rows[i][3] for i, w in weights), F(0))
        enclosure = _norm_enclosure(rows, interval, weights)
        return (rhs_upper < 0 and rhs_upper**2
                > radius2*enclosure['squared_norm_upper'])
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def propose_cell_exclusion(rows, radius2, interval):
    """Use one exact midpoint dual, then verify the entire supplied cell.

    No feasible-point result for the uncertain cell is returned. In particular,
    a feasible relaxed midpoint is not a physical reconstruction. A finite
    search/partition driver must retain all unresolved cells and endpoints.
    """
    rows, radius2, interval = _inputs(rows, radius2, interval)
    center = (interval[0]+interval[1])/2
    answer = solve_disk(rows_at(rows, center), radius2)
    certificate = None
    if not answer['feasible']:
        proposed = dict(kind='rotor_cell_exclusion',
                        multipliers=answer['certificate']['multipliers'])
        if verify_cell_exclusion(rows, radius2, interval, proposed):
            certificate = proposed
    return dict(status='excluded' if certificate else 'unresolved',
                certificate=certificate, midpoint_relaxation_feasible=answer['feasible'],
                whole_cell=bool(certificate), optical_record_evaluations=0,
                full18_recovery_supplied=False)


def rectangle_outer_rows(rectangles, *, phase_tangent_upper, sign=1):
    """Create rows from outer normal rectangles and an outer phase sector.

    These inputs must enclose all compatible normals in the whole upstream
    cell, with all branch/disjunction obligations retained by the caller.
    A larger positive sector tangent is an outer bound for either sign.
    This routine does not derive rectangles from measured screen positions.
    """
    slope = _q(phase_tangent_upper)
    if slope <= 0 or isinstance(sign, bool) or sign not in (-1, 1):
        raise ValueError('Positive outer tangent and sign +/-1 required')
    rows = [(0, -slope*sign, F(1), F(0)), (0, -slope*sign, F(-1), F(0))]
    for k, rectangle in enumerate(rectangles):
        if len(rectangle) != 2 or any(len(pair) != 2 for pair in rectangle):
            raise ValueError('Expected two interval pairs per rectangle')
        (xl, xu), (yl, yu) = [tuple(map(_q, pair)) for pair in rectangle]
        if xl > xu or yl > yu:
            raise ValueError('Unordered rectangle')
        rows.extend(((k, 1, 0, xu), (k, -1, 0, -xl),
                     (k, 0, 1, yu), (k, 0, -1, -yl)))
    return tuple(rows)
