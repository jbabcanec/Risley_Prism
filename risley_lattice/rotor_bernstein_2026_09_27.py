"""Cancellation-preserving rational bounds for a continuous rotor support.

No optical data or physical states are generated. A support is a nonnegative
sum of caller-supplied rotating halfplanes. Its squared normal norm is a
rational univariate polynomial. Positive-denominator Bernstein coefficients
bound that quotient over a whole closed speed interval, including endpoints.
Resource limits fall back to the existing validated Lipschitz enclosure.
"""
from fractions import Fraction as F
from math import comb
from collections.abc import Mapping

from .rotor_cell_exclusion import (
    _inputs, _multipliers, _norm_enclosure, _sqrt_upper,
)


def _positive_integer(value, name, *, minimum=1, maximum=4096):
    if (isinstance(value, bool) or not isinstance(value, int)
            or not minimum <= value <= maximum):
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum}]')
    return value


def _add_product(out, left, right, scale):
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                if b:
                    out[i+j] += scale*a*b


def _one_plus_square(power):
    out = [F(0)]*(2*power+1)
    for j in range(power+1):
        out[2*j] = F(comb(power, j))
    return out


def squared_norm_polynomials(rows, multipliers, *, max_degree=64):
    """Return P,Q with ||sum lambda*normal(h)||^2=P(h)/Q(h).

    Only sample-index differences occur. Equal-index directions are combined
    exactly before forming pair correlations. Q=(1+h^2)^span is positive.
    None is a resource outcome, never an exclusion.
    """
    rows, _, _ = _inputs(rows, 0, (F(0), F(0)))
    weights = _multipliers(multipliers, len(rows))
    _positive_integer(max_degree, 'max_degree', minimum=0, maximum=1024)
    grouped = {}
    for i, w in weights:
        k, c, s, _ = rows[i]
        x, y = grouped.get(k, (F(0), F(0)))
        grouped[k] = (x+w*c, y+w*s)
    grouped = {k: v for k, v in grouped.items() if v != (0, 0)}
    if not grouped:
        return dict(numerator=(F(0),), denominator=(F(1),), degree=0,
                    relative_span=0, active_indices=())
    items = sorted(grouped.items())
    span = items[-1][0]-items[0][0]
    degree = 2*span
    if degree > max_degree:
        return None
    den = _one_plus_square(span)
    constant = sum((x*x+y*y for _, (x, y) in items), F(0))
    num = [constant*x for x in den]
    for i, (ki, (xi, yi)) in enumerate(items):
        for kj, (xj, yj) in items[i+1:]:
            m = kj-ki
            dot, det = xi*xj+yi*yj, xi*yj-yi*xj
            # Re/Im (1+i*h)^(2*m) divided by (1+h*h)^m.
            pair = [F(0)]*(2*m+1)
            for j in range(2*m+1):
                pair[j] = 2*comb(2*m, j)*((-1)**(j//2))*(det if j % 2 else dot)
            _add_product(num, pair, _one_plus_square(span-m), F(1))
    return dict(numerator=tuple(num), denominator=tuple(den), degree=degree,
                relative_span=span, active_indices=tuple(k for k, _ in items))


def _bernstein(power, lower, upper):
    """Exact degree-preserving power-to-Bernstein conversion on [lower,upper]."""
    n = len(power)-1
    width = upper-lower
    # q_j is the coefficient after h=lower+width*t.
    q = [sum((power[k]*comb(k, j)*lower**(k-j)
              for k in range(j, n+1)), F(0))*width**j for j in range(n+1)]
    return tuple(sum((q[j]*F(comb(i, j), comb(n, j))
                      for j in range(i+1)), F(0)) for i in range(n+1))


def _half_split(coefficients):
    work = list(coefficients)
    left, right = [work[0]], [work[-1]]
    while len(work) > 1:
        work = [(a+b)/2 for a, b in zip(work, work[1:])]
        left.append(work[0])
        right.append(work[-1])
    return tuple(left), tuple(reversed(right))


def _bits_ok(values, maximum):
    return all(max(v.numerator.bit_length(), v.denominator.bit_length()) <= maximum
               for v in values)


def norm_enclosure(rows, interval, multipliers, *, max_degree=64,
                   subdivision_depth=2, max_rational_bits=16384):
    """Certified norm bound, no worse than the existing Lipschitz bound.

    All 2**depth closed leaves cover the supplied interval. On each leaf with
    positive denominator coefficients, P/Q is a convex combination of the
    coefficient ratios. Other leaves keep their old sound bound. A hard degree
    or rational-size cap preserves the old whole-cell bound unchanged.
    """
    rows, _, interval = _inputs(rows, 0, interval)
    weights = _multipliers(multipliers, len(rows))
    _positive_integer(subdivision_depth, 'subdivision_depth', minimum=0, maximum=8)
    _positive_integer(max_rational_bits, 'max_rational_bits', maximum=1048576)
    baseline = _norm_enclosure(rows, interval, weights)
    result = dict(method='rational_bernstein_with_validated_fallback',
                  squared_norm_upper=baseline['squared_norm_upper'],
                  baseline_squared_norm_upper=baseline['squared_norm_upper'],
                  interval=interval, multipliers=weights, leaves=(),
                  optical_record_evaluations=0, full18_recovery_supplied=False)
    polynomials = squared_norm_polynomials(rows, weights, max_degree=max_degree)
    if polynomials is None:
        result['termination'] = 'degree_limit'
        return result
    result['degree'] = polynomials['degree']
    num, den = polynomials['numerator'], polynomials['denominator']
    if not _bits_ok(num+den, max_rational_bits):
        result['termination'] = 'rational_bit_limit'
        return result
    a, b = interval
    nb, db = _bernstein(num, a, b), _bernstein(den, a, b)
    if not _bits_ok(nb+db, max_rational_bits):
        result['termination'] = 'rational_bit_limit'
        return result
    pending = [(a, b, nb, db, 0)]
    leaves = []
    while pending:
        lo, hi, n, d, depth = pending.pop()
        if depth < subdivision_depth and lo < hi:
            nl, nr = _half_split(n)
            dl, dr = _half_split(d)
            if not _bits_ok(nl+nr+dl+dr, max_rational_bits):
                result['termination'] = 'rational_bit_limit'
                return result
            mid = (lo+hi)/2
            pending.extend(((mid, hi, nr, dr, depth+1), (lo, mid, nl, dl, depth+1)))
            continue
        fallback = _norm_enclosure(rows, (lo, hi), weights)['squared_norm_upper']
        positive = all(v > 0 for v in d)
        ratio = max(x/y for x, y in zip(n, d)) if positive else None
        if ratio is not None and ratio < 0:
            raise ArithmeticError('Squared-norm identity produced a negative upper bound')
        upper = min(fallback, ratio) if positive else fallback
        leaves.append(dict(interval=(lo, hi), squared_norm_upper=upper,
                           positive_denominator=positive,
                           bernstein_ratio_upper=ratio, fallback_upper=fallback))
    result['leaves'] = tuple(leaves)
    result['squared_norm_upper'] = min(result['squared_norm_upper'],
                                       max(leaf['squared_norm_upper'] for leaf in leaves))
    result['termination'] = 'enclosed'
    return result


def supported_rhs_cut(rows, radius2, interval, multipliers, *, sqrt_bits=80,
                      max_degree=64, subdivision_depth=2, max_rational_bits=16384):
    """Necessary shared-RHS cut sum(lambda*b)>=-Gamma for every speed in cell."""
    rows, radius2, interval = _inputs(rows, radius2, interval)
    weights = _multipliers(multipliers, len(rows))
    enclosure = norm_enclosure(rows, interval, weights, max_degree=max_degree,
                               subdivision_depth=subdivision_depth,
                               max_rational_bits=max_rational_bits)
    gamma = _sqrt_upper(radius2*enclosure['squared_norm_upper'], sqrt_bits)
    return dict(multipliers=weights, lower=-gamma, norm_enclosure=enclosure,
                continuous_speed_interval=interval,
                options=dict(sqrt_bits=sqrt_bits, max_degree=max_degree,
                             subdivision_depth=subdivision_depth,
                             max_rational_bits=max_rational_bits),
                optical_record_evaluations=0, full18_recovery_supplied=False)


def verify_supported_rhs_cut(rows, radius2, interval, multipliers, cut):
    """Bind a cut back to these actual directions, weights, radius, and cell."""
    if not isinstance(cut, Mapping):
        return False
    try:
        options = cut.get('options', {})
        if set(options)-{'sqrt_bits', 'max_degree', 'subdivision_depth', 'max_rational_bits'}:
            return False
        recomputed = supported_rhs_cut(rows, radius2, interval, multipliers, **options)
        lower = cut['lower']
        if isinstance(lower, bool) or not isinstance(lower, (int, F)):
            return False
        return (lower == recomputed['lower']
                and _multipliers(cut['multipliers'], len(rows)) == recomputed['multipliers'])
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def verify_cell_exclusion(rows, radius2, interval, certificate):
    """Recompute actual rows/interval; reported bounds cannot authorize rejection."""
    rows, radius2, interval = _inputs(rows, radius2, interval)
    try:
        if certificate['kind'] != 'rotor_bernstein_exclusion':
            return False
        weights = _multipliers(certificate['multipliers'], len(rows))
        options = certificate.get('options', {})
        if set(options)-{'max_degree', 'subdivision_depth', 'max_rational_bits'}:
            return False
        enclosure = norm_enclosure(rows, interval, weights, **options)
        rhs = sum((w*rows[i][3] for i, w in weights), F(0))
        return rhs < 0 and rhs*rhs > radius2*enclosure['squared_norm_upper']
    except (KeyError, TypeError, ValueError, IndexError):
        return False
