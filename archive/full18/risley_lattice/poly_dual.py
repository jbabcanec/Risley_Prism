"""Exact residual-corrected bounds for a sparse LP on a finite rational box.

The caller supplies an LP ``Aeq*x=beq, Aub*x<=bub, l<=x<=u`` and arbitrary
finite dual proposals. No numerical optimizer or feasibility claim is trusted.
Signed equality multipliers and nonnegative inequality multipliers give a
valid objective bound after the dual residual is supported over the full box.

All arithmetic after input conversion uses Fraction. In particular, a float
means its exact stored binary value, not an enclosing interval or an intended
decimal. It remains the caller's obligation to prove that this LP contains the
original feasible set. This module proves bounds for the supplied LP only.
"""
from collections.abc import Mapping
from fractions import Fraction
import math
from numbers import Integral
import operator


SCHEMA = 'risley.poly_dual.v1'


def exact_rational(value):
    """Convert int, finite binary float, Fraction, string, or encoded rational.

    JSON rationals have string fields ``numerator`` and ``denominator``.
    Strings such as '1/10' or '0.1' specify exact rational values. Objects with
    ``as_integer_ratio`` (including NumPy floating scalars) retain that exact
    ratio; there is no intermediate conversion to Python float.
    """
    if isinstance(value, bool):
        raise ValueError('Boolean is not a rational coefficient')
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    if isinstance(value, Mapping):
        if set(value) != {'numerator', 'denominator'}:
            raise ValueError('Malformed encoded rational')
        # Parsing as decimal integers, rather than int(float), prevents a
        # malformed noninteger field from being silently truncated.
        return Fraction(int(str(value['numerator'])), int(str(value['denominator'])))
    if isinstance(value, str):
        return Fraction(value)
    if hasattr(value, 'as_integer_ratio'):
        try:
            numerator, denominator = value.as_integer_ratio()
            return Fraction(numerator, denominator)
        except (OverflowError, ValueError) as error:
            raise ValueError('Coefficients and bounds must be finite') from error
    raise TypeError(f'Unsupported rational coefficient type: {type(value).__name__}')


def encode_rational(value):
    """Canonical, JSON-safe exact rational serialization."""
    value = exact_rational(value)
    return {'numerator': str(value.numerator), 'denominator': str(value.denominator)}


def _column(value, dimension):
    if isinstance(value, bool):
        raise ValueError('Boolean column index')
    try:
        column = operator.index(value)
    except TypeError as error:
        raise ValueError('Sparse column indices must be integers') from error
    if not 0 <= column < dimension:
        raise ValueError(f'Column {column} outside dimension {dimension}')
    return column


def _row(row, dimension):
    """Coalesce duplicate sparse entries exactly; discard exact zeros."""
    entries = row.items() if isinstance(row, Mapping) else row
    result = {}
    for entry in entries:
        try:
            column, value = entry
        except (TypeError, ValueError) as error:
            raise ValueError('Sparse rows require (column, coefficient) pairs') from error
        column = _column(column, dimension)
        result[column] = result.get(column, Fraction(0)) + exact_rational(value)
    return {column: value for column, value in result.items() if value}


def _objective(value, dimension):
    if isinstance(value, Mapping):
        return _row(value, dimension)
    value = list(value)
    if not value:
        return {}
    # Sparse objective pair lists use the same representation as rows.
    if value and isinstance(value[0], (list, tuple)):
        return _row(value, dimension)
    if len(value) != dimension:
        raise ValueError('Dense objective length must match bounds')
    return _row(enumerate(value), dimension)


def _rows_with_rhs(rows, rhs, multipliers, dimension, *, nonnegative):
    rows = [_row(row, dimension) for row in rows]
    rhs = [exact_rational(value) for value in rhs]
    multipliers = [exact_rational(value) for value in multipliers]
    if len(rows) != len(rhs) or len(rows) != len(multipliers):
        raise ValueError('Constraint rows, right-hand sides, and multipliers must match')
    if nonnegative and any(value < 0 for value in multipliers):
        raise ValueError('Inequality multipliers must be nonnegative')
    return rows, rhs, multipliers


def _encode_row(row):
    return [[column, encode_rational(value)] for column, value in sorted(row.items())]


def _display_bound(value, sense):
    """One directed binary64 bound for display; exact_bound is authoritative."""
    try:
        rounded = float(value)
    except OverflowError:
        return None
    if not math.isfinite(rounded):
        return None
    if sense == 'lower' and Fraction.from_float(rounded) > value:
        rounded = math.nextafter(rounded, -math.inf)
    if sense == 'upper' and Fraction.from_float(rounded) < value:
        rounded = math.nextafter(rounded, math.inf)
    return rounded if math.isfinite(rounded) else None


def verify_bound(objective, eq_rows, eq_rhs, ub_rows, ub_rhs, bounds,
                 eq_mult, ub_mult, *, sense='lower', include_witness=True):
    """Certify a lower or upper bound on ``objective @ x`` for every feasible x.

    Rows are mappings ``{column: coefficient}`` or iterables of pairs; duplicate
    columns are summed exactly. The objective accepts those representations or
    a dense vector. Bounds are finite ordered ``(lower, upper)`` pairs.

    For a lower bound, r=c-Aeq.T*lambda+Aub.T*mu and the bound is
    lambda*beq-mu*bub + min_{l<=x<=u} r*x. For an upper bound, change the two
    inequality-multiplier signs and use the maximum box support. Thus any
    nonnegative mu and signed lambda work, even with arbitrarily bad residuals.

    A successful return proves the indicated inequality, including vacuously
    for an infeasible LP. It does not establish existence of a feasible point.
    The optional witness contains the exact LP and dual proposal, for replay.
    SciPy minimization marginals suggest lambda=eqlin.marginals and
    mu=-ineqlin.marginals for a lower bound; reject or clip negative mu before
    calling. For an upper bound, solve with -objective and negate lambda.
    """
    if sense not in ('lower', 'upper'):
        raise ValueError("sense must be 'lower' or 'upper'")
    box = []
    for bound in bounds:
        try:
            lower, upper = bound
        except (TypeError, ValueError) as error:
            raise ValueError('Each variable requires finite lower and upper bounds') from error
        lower, upper = exact_rational(lower), exact_rational(upper)
        if lower > upper:
            raise ValueError('Variable lower bound exceeds upper bound')
        box.append((lower, upper))
    dimension = len(box)
    objective = _objective(objective, dimension)
    eq_rows, eq_rhs, eq_mult = _rows_with_rhs(
        eq_rows, eq_rhs, eq_mult, dimension, nonnegative=False)
    ub_rows, ub_rhs, ub_mult = _rows_with_rhs(
        ub_rows, ub_rhs, ub_mult, dimension, nonnegative=True)
    inequality_sign = -1 if sense == 'lower' else 1
    constant = sum((value * rhs for value, rhs in zip(eq_mult, eq_rhs)), Fraction(0))
    constant += inequality_sign * sum((value * rhs for value, rhs in zip(ub_mult, ub_rhs)), Fraction(0))
    residual = dict(objective)
    for rows, multipliers, sign in ((eq_rows, eq_mult, -1),
                                    (ub_rows, ub_mult, -inequality_sign)):
        for row, multiplier in zip(rows, multipliers):
            if multiplier:
                for column, coefficient in row.items():
                    residual[column] = residual.get(column, Fraction(0)) + sign * multiplier * coefficient
    residual = {column: value for column, value in residual.items() if value}
    correction = Fraction(0)
    support_entries = []
    for column, coefficient in sorted(residual.items()):
        lower, upper = box[column]
        choose_lower = (coefficient > 0) == (sense == 'lower')
        endpoint = lower if choose_lower else upper
        correction += coefficient * endpoint
        support_entries.append([column, encode_rational(endpoint)])
    exact_bound = constant + correction
    display = _display_bound(exact_bound, sense)
    result = dict(verified=True, sense=sense, exact_bound=encode_rational(exact_bound),
                  bound=display, display_overflow=display is None,
                  dual_constant=encode_rational(constant),
                  box_correction=encode_rational(correction),
                  residual=_encode_row(residual), box_support_point=support_entries,
                  feasible_existence_proved=False,
                  arithmetic='Exact rational inputs and residual correction; directed binary64 display',
                  scope='Objective bound for every feasible point of the supplied LP only')
    if include_witness:
        result['witness'] = dict(
            schema=SCHEMA, sense=sense, objective=_encode_row(objective),
            eq_rows=[_encode_row(row) for row in eq_rows], eq_rhs=list(map(encode_rational, eq_rhs)),
            ub_rows=[_encode_row(row) for row in ub_rows], ub_rhs=list(map(encode_rational, ub_rhs)),
            bounds=[[encode_rational(lower), encode_rational(upper)] for lower, upper in box],
            eq_mult=list(map(encode_rational, eq_mult)), ub_mult=list(map(encode_rational, ub_mult)))
    return result


def replay_bound(witness, *, include_witness=False):
    """Recompute a serialized certificate; no numerical LP solve is performed."""
    if witness.get('schema') != SCHEMA:
        raise ValueError('Unknown polynomial LP witness schema')
    return verify_bound(
        witness['objective'], witness['eq_rows'], witness['eq_rhs'],
        witness['ub_rows'], witness['ub_rhs'], witness['bounds'],
        witness['eq_mult'], witness['ub_mult'], sense=witness['sense'],
        include_witness=include_witness)
