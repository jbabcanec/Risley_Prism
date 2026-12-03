"""Exact bounded LP objective certificates from arbitrary nonnegative weights.

For A*x <= b and x in a closed finite box, every lambda >= 0 gives
  c*x >= min_box (c + A.T*lambda)*x - lambda*b.
The residual c+A.T*lambda is kept exactly; neither stationarity nor numerical
optimality is assumed. These certificates are conditional on the supplied
linear rows and box. Native optical contraction additionally requires the
canonical graph, primitive relaxation, snapshot and original-cell bindings.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import math
import linear_dual
from linear_dual import digest


def _q(value):
    """An exact rational; binary floats mean their exact stored values."""
    if isinstance(value, bool):
        raise ValueError('Boolean is not a rational coefficient')
    if isinstance(value, (tuple, list)):
        if (len(value) != 2 or any(type(v) is not int for v in value)
                or value[1] <= 0):
            raise ValueError('Expected an integer numerator and positive denominator')
        return F(*value)
    if not isinstance(value, (F, int, float, str)):
        raise ValueError('Expected an exact rational or finite stored number')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Finite coefficient required')
    return F(value)


def _box(bounds):
    pairs = tuple(tuple(_q(v) for v in pair) for pair in bounds)
    if not pairs or any(len(p) != 2 or p[0] > p[1] for p in pairs):
        raise ValueError('A nonempty ordered finite box is required')
    return pairs


def _coefficients(values, size):
    combined = {}
    for item in values:
        if len(item) != 2:
            raise ValueError('Expected an index and coefficient')
        j, value = item
        if type(j) is not int or not 0 <= j < size:
            raise ValueError('Invalid variable index')
        combined[j] = combined.get(j, F(0)) + _q(value)
    return tuple(sorted((j, c) for j, c in combined.items() if c))


def sources():
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(linear_dual.__file__))}


def exact_certificate(rows, bounds, objective, weights):
    """Return a checked lower bound for sparse objective ``[(index, c), ...]``.

    Duplicated objective/row indices are summed exactly. All rows are checked,
    including rows with zero weight. Empty rows/objectives are legitimate.
    """
    rows = tuple(rows)
    bounds = _box(bounds)
    objective = _coefficients(objective, len(bounds))
    weights = tuple(_q(v) for v in weights)
    if len(weights) != len(rows) or any(v < 0 for v in weights):
        raise ValueError('One nonnegative weight per linear row is required')
    checked = tuple((_coefficients(row['coefficients'], len(bounds)), _q(row['rhs']))
                    for row in rows)
    combined = dict(objective)
    active = []
    rhs = F(0)
    for i, ((coefficients, value), weight) in enumerate(zip(checked, weights)):
        if not weight:
            continue
        active.append((i, weight))
        rhs += weight * value
        for j, c in coefficients:
            combined[j] = combined.get(j, F(0)) + weight * c
    residual = tuple(sorted((j, c) for j, c in combined.items() if c))
    minimum = sum((c * bounds[j][0 if c >= 0 else 1] for j, c in residual), F(0))
    return dict(schema='exact_bounded_linear_objective.v2',
        objective=list(objective), objective_binding=digest(objective),
        exact_lower_bound=minimum-rhs, exact_box_minimum=minimum,
        exact_weighted_rhs=rhs, active_weights=active,
        weights_binding=digest(weights), combined_coefficients=list(residual),
        rows_binding=digest(rows), bounds_binding=digest(bounds),
        row_count=len(rows), variables=len(bounds), source_hashes=sources(),
        lower_bound_proved=True, numerical_optimality_assumed=False,
        requires_stationarity=False, native_contraction_claimed=False,
        global_recovery_proved=False)


# Preserve the API used by the proposal runner.
certificate = exact_certificate


def _weights(rows, report):
    weights = [F(0)] * len(rows)
    used = set()
    for item in report['active_weights']:
        if len(item) != 2:
            raise ValueError('Malformed active row weight')
        i, value = item
        weight = _q(value)
        if type(i) is not int or not 0 <= i < len(rows) or i in used or weight <= 0:
            raise ValueError('Active row weights must be unique and positive')
        used.add(i)
        weights[i] = weight
    return weights


def verify(rows, bounds, objective, report):
    """Recompute from explicit caller rows, box and objective; reject tampering."""
    try:
        rows = tuple(rows)
        rebuilt = exact_certificate(rows, bounds, objective, _weights(rows, report))
        return digest(rebuilt) == digest(report)
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError):
        return False


def coordinate_objective(index, side, variables):
    if type(variables) is not int or variables < 1 or type(index) is not int or not 0 <= index < variables:
        raise ValueError('Invalid coordinate index or dimension')
    if side not in ('lower', 'upper'):
        raise ValueError('Coordinate side must be lower or upper')
    return [(index, F(1 if side == 'lower' else -1))]


def coordinate_certificate(rows, bounds, index, side, weights):
    bounds = _box(bounds)
    objective = coordinate_objective(index, side, len(bounds))
    proof = exact_certificate(rows, bounds, objective, weights)
    value = proof['exact_lower_bound'] * (1 if side == 'lower' else -1)
    return dict(schema='exact_linear_coordinate_bound.v1', coordinate=index,
        side=side, exact_coordinate_bound=value, linear_certificate=proof,
        native_contraction_claimed=False, global_recovery_proved=False)


def verify_coordinate(rows, bounds, index, side, report):
    try:
        rows = tuple(rows)
        proof = report['linear_certificate']
        rebuilt = coordinate_certificate(rows, bounds, index, side, _weights(rows, proof))
        return digest(rebuilt) == digest(report)
    except (KeyError, TypeError, ValueError, ArithmeticError, OSError):
        return False


def outer_float(value, side):
    """Round a lower bound down or an upper bound up to finite binary64."""
    value = _q(value)
    if side not in ('lower', 'upper'):
        raise ValueError('Coordinate side must be lower or upper')
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError('No finite binary64 conversion') from error
    if not math.isfinite(result):
        raise ValueError('No finite binary64 conversion')
    if side == 'lower' and F(result) > value:
        result = math.nextafter(result, -math.inf)
    if side == 'upper' and F(result) < value:
        result = math.nextafter(result, math.inf)
    if not math.isfinite(result):
        raise ValueError('No finite outward binary64 bound')
    return result


def coordinate_bound(rows, bounds, index, side, report, *, as_float=False):
    """Return a one-sided bound only after complete conditional linear replay."""
    if type(as_float) is not bool:
        raise ValueError('as_float must be boolean')
    if not verify_coordinate(rows, bounds, index, side, report):
        raise ValueError('Invalid coordinate-bound certificate')
    value = _q(report['exact_coordinate_bound'])
    return outer_float(value, side) if as_float else value
