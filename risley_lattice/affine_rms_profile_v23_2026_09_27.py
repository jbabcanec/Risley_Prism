"""Exact four-affine box quadratic profiles with one original budget per axis.

This module accepts unrelated rational linear data, never optical objects.
Rank-safe face enumeration proposes a point; a fresh exact KKT check alone
authorizes the bound. Source binding belongs to a separate symbolic compiler.
"""
from fractions import Fraction as F
from itertools import product

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest

SCHEMA = 'risley.affine_rms_profile.v23'


def _finish(value):
    value['certificate_sha256'] = _digest(value)
    return value


def affine_rms_problem(matrix, rhs, affine_box, axes, *, sample_count,
                       axis_rms, row_ids=None):
    """Declare residual A*z-b, where z is ONE shared vector in the full box.

    Each selected axis may have at most sample_count rows. A subset retains
    the ORIGINAL sample count in its noise budget. Exact int/Fraction only.
    """
    A = tuple(tuple(map(_q, row)) for row in matrix)
    b = tuple(map(_q, rhs))
    box = tuple(tuple(map(_q, pair)) for pair in affine_box)
    ax = tuple(axes)
    eta = tuple(map(_q, axis_rms))
    ids = tuple(str(i) for i in range(len(b))) if row_ids is None else tuple(row_ids)
    if (not b or len(A) != len(b) or any(len(row) != 4 for row in A)
            or len(box) != 4 or any(len(p) != 2 or p[0] > p[1] for p in box)
            or len(ax) != len(b) or any(type(a) is not int or a not in (0, 1) for a in ax)
            or type(sample_count) is not int or sample_count < 1
            or any(ax.count(a) > sample_count for a in (0, 1))
            or len(eta) != 2 or min(eta) < 0
            or len(ids) != len(b) or any(type(s) is not str for s in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Aligned exact four-affine rows, native count and axis budgets required')
    core = dict(matrix=A, rhs=b, affine_box=box, axes=ax, row_ids=ids,
                sample_count=sample_count, axis_rms=eta)
    return dict(core, schema=SCHEMA+'.problem', problem_sha256=_digest(core),
                source_binding_verified=False, physical_existence_proved=False)


def _problem(p):
    fresh = affine_rms_problem(p['matrix'], p['rhs'], p['affine_box'], p['axes'],
        sample_count=p['sample_count'], axis_rms=p['axis_rms'], row_ids=p['row_ids'])
    if _digest(fresh) != _digest(p):
        raise ValueError('Problem metadata or actual row context changed')
    return fresh


def quadratic_data(problem, axis_weights=(1, 1), ridge=0):
    """Actual normalized Gram data, with no matrix inverse or rank premise."""
    p = _problem(problem)
    weights = tuple(map(_q, axis_weights)); delta = _q(ridge)
    if len(weights) != 2 or min(weights) < 0 or sum(weights) <= 0 or delta < 0:
        raise ValueError('Nonzero nonnegative axis weights and nonnegative ridge required')
    mid = tuple((lo+hi)/2 for lo, hi in p['affine_box'])
    rad = tuple((hi-lo)/2 for lo, hi in p['affine_box'])
    C = tuple(tuple(a*r for a, r in zip(row, rad)) for row in p['matrix'])
    b = tuple(y-sum((a*m for a, m in zip(row, mid)), F(0))
              for row, y in zip(p['matrix'], p['rhs']))
    w = tuple(weights[a] for a in p['axes'])
    G = tuple(tuple(sum((wr*row[i]*row[j] for wr, row in zip(w, C)), F(0))
                    for j in range(4)) for i in range(4))
    h = tuple(sum((wr*row[i]*y for wr, row, y in zip(w, C, b)), F(0)) for i in range(4))
    c = sum((wr*y*y for wr, y in zip(w, b)), F(0))
    H = tuple(tuple(G[i][j]+(delta if i == j else 0) for j in range(4)) for i in range(4))
    budget = p['sample_count']*sum((weights[a]*p['axis_rms'][a]**2 for a in (0, 1)), F(0))
    return dict(problem=p, axis_weights=weights, ridge=delta, midpoint=mid, radii=rad,
                matrix=C, rhs=b, gram=G, regularized_gram=H, linear=h, constant=c,
                weighted_noise_budget=budget)


def _quadratic(H, h, c, x):
    return c-2*sum((a*b for a, b in zip(h, x)), F(0))+sum(
        (x[i]*H[i][j]*x[j] for i in range(4) for j in range(4)), F(0))


def certify_affine_rms(problem, axis_weights, normalized_point, *, ridge=0):
    """Independently check a global box optimum by exact convex KKT identities.

    For delta>0 the returned lower subtracts 4*delta from the regularized
    minimum. It bounds the ORIGINAL objective, not a replacement objective.
    """
    data = quadratic_data(problem, axis_weights, ridge)
    x = tuple(map(_q, normalized_point))
    if len(x) != 4 or any(abs(v) > 1 for v in x):
        raise ValueError('Normalized witness must lie in the entire closed cube')
    H, h = data['regularized_gram'], data['linear']
    gradient = tuple(2*(sum((H[i][j]*x[j] for j in range(4)), F(0))-h[i]) for i in range(4))
    plus, minus = [], []
    for v, g in zip(x, gradient):
        if v == 1 and g <= 0:
            plus.append(-g); minus.append(F(0))
        elif v == -1 and g >= 0:
            plus.append(F(0)); minus.append(g)
        elif g == 0:
            plus.append(F(0)); minus.append(F(0))
        else:
            raise ValueError('Actual box KKT stationarity/sign check failed')
    z = tuple(m+r*v for m, r, v in zip(data['midpoint'], data['radii'], x))
    original = _quadratic(data['gram'], h, data['constant'], x)
    regularized = original+data['ridge']*sum(v*v for v in x)
    lower = max(F(0), regularized-4*data['ridge'])
    p = data['problem']
    errors = tuple(sum(((sum((a*v for a, v in zip(row, z)), F(0))-y)**2
        for row, y, axis in zip(p['matrix'], p['rhs'], p['axes']) if axis == k), F(0)) for k in (0, 1))
    shifted = tuple(h[i]+(minus[i]-plus[i])/2 for i in range(4))
    assert all(sum((H[i][j]*x[j] for j in range(4)), F(0)) == shifted[i] for i in range(4))
    # This is the source compiler's dual formula evaluated without division.
    dual = data['constant']-sum(plus)-sum(minus)-sum((a*b for a, b in zip(shifted, x)), F(0))
    assert dual == regularized
    return _finish(dict(schema=SCHEMA+'.certificate', status='ready', problem=p,
        axis_weights=data['axis_weights'], ridge=data['ridge'], normalized_point=x,
        affine_point=z, regularized_minimum=regularized,
        minimum=original if data['ridge'] == 0 else None,
        raw_profile_lower_bound=regularized-4*data['ridge'],
        profile_lower_bound=lower, profile_upper_bound=original,
        upper_multipliers=tuple(plus), lower_multipliers=tuple(minus),
        shifted_linear=shifted, gradient=gradient, separate_axis_squared_errors=errors,
        weighted_noise_budget=data['weighted_noise_budget'],
        affine_relaxation_excluded=lower > data['weighted_noise_budget'],
        affine_witness_compatible=all(errors[a] <= p['sample_count']*p['axis_rms'][a]**2 for a in (0, 1)),
        source_binding_verified=False, physical_existence_proved=False,
        actual_optical_exclusion_proved=False, ridge_penalty_removed=True))


def verify_affine_rms(problem, certificate, *, axis_weights=(1, 1), ridge=0):
    """Replay against caller-owned rows, budgets, weights and ridge."""
    try:
        actual = certify_affine_rms(problem, axis_weights, certificate['normalized_point'], ridge=ridge)
        return _digest(actual) == _digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return False


def _bits_ok(values, maximum):
    for value in values:
        if isinstance(value, (tuple, list)):
            _bits_ok(value, maximum)
        else:
            q = _q(value)
            if max(abs(q.numerator).bit_length(), q.denominator.bit_length()) > maximum:
                raise ArithmeticError('rational_bit_limit')


def _pd_solve(matrix, rhs, max_bits):
    """Exact LDL; nonpositive pivot means this free face is not PD."""
    n = len(rhs)
    L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    D = []
    for i in range(n):
        pivot = matrix[i][i]-sum((L[i][k]**2*D[k] for k in range(i)), F(0))
        if pivot <= 0:
            return None
        D.append(pivot)
        for j in range(i+1, n):
            L[j][i] = (matrix[j][i]-sum((L[j][k]*L[i][k]*D[k] for k in range(i)), F(0)))/pivot
        _bits_ok((L, D), max_bits)
    y = []
    for i in range(n):
        y.append(rhs[i]-sum((L[i][k]*y[k] for k in range(i)), F(0)))
    z = [y[i]/D[i] for i in range(n)]
    x = [F(0)]*n
    for i in range(n-1, -1, -1):
        x[i] = z[i]-sum((L[k][i]*x[k] for k in range(i+1, n)), F(0))
    _bits_ok((x, y, z), max_bits)
    return tuple(x)


def solve_affine_rms(problem, *, axis_weights=(1, 1), ridge=0,
                     max_faces=81, max_rational_bits=16384):
    """At most 3**4 faces; no singular solve, floating optimizer or optical API.

    A cap without an exact KKT witness returns unresolved, with no lower bound.
    KKT may complete early. Arithmetic caps bound retained rational sizes,
    not a claimed operating-system runtime or memory guarantee.
    """
    if type(max_faces) is not int or not 0 <= max_faces <= 81:
        raise ValueError('Face cap must be an integer in 0..81')
    if type(max_rational_bits) is not int or max_rational_bits < 1:
        raise ValueError('Positive rational bit cap required')
    data = quadratic_data(problem, axis_weights, ridge)
    out = dict(schema=SCHEMA+'.solve', status='unresolved', faces_visited=0,
               certificate=None, profile_lower_bound=None,
               affine_relaxation_excluded=False, source_binding_verified=False,
               actual_optical_exclusion_proved=False, physical_existence_proved=False)
    H, h = data['regularized_gram'], data['linear']
    try:
        _bits_ok((H, h, data['constant']), max_rational_bits)
        for face in product((0, -1, 1), repeat=4):
            if out['faces_visited'] >= max_faces:
                out['reason'] = 'face_limit'; return out
            out['faces_visited'] += 1
            free = tuple(i for i in range(4) if face[i] == 0)
            fixed = tuple(i for i in range(4) if face[i] != 0)
            rhs = tuple(h[i]-sum((H[i][j]*face[j] for j in fixed), F(0)) for i in free)
            reduced = tuple(tuple(H[i][j] for j in free) for i in free)
            solution = _pd_solve(reduced, rhs, max_rational_bits)
            if solution is None or any(abs(v) > 1 for v in solution):
                continue
            x = list(map(F, face))
            for i, v in zip(free, solution):
                x[i] = v
            try:
                certificate = certify_affine_rms(problem, axis_weights, x, ridge=ridge)
            except ValueError:
                continue
            _bits_ok((certificate['regularized_minimum'], certificate['upper_multipliers'],
                      certificate['lower_multipliers'], certificate['affine_point']), max_rational_bits)
            out.update(status='ready', certificate=certificate,
                       profile_lower_bound=certificate['profile_lower_bound'],
                       affine_relaxation_excluded=certificate['affine_relaxation_excluded'])
            return out
        raise AssertionError('PSD box quadratic must have an independent-column minimizing face')
    except ArithmeticError as error:
        out['reason'] = str(error); return out


def search_axis_weights(problem, *, max_denominator=8, max_profiles=64,
                        max_faces=81, max_rational_bits=16384):
    """Finite rational weight proposal schedule; failure is NOT feasibility.

    Increasing denominators exhaust the dense simplex of rational axis weights.
    An incompatible fixed rational problem is eventually strictly separated
    when all profile/resource caps also admit each finite exact computation.
    """
    p = _problem(problem)
    if type(max_denominator) is not int or max_denominator < 1 or type(max_profiles) is not int or max_profiles < 0:
        raise ValueError('Positive denominator cap and nonnegative profile cap required')
    seen = set(); events = []
    for denominator in range(1, max_denominator+1):
        for numerator in range(denominator+1):
            w = F(numerator, denominator)
            if w in seen:
                continue
            seen.add(w)
            if len(events) >= max_profiles:
                return dict(status='unresolved', reason='profile_limit', events=tuple(events), certificate=None,
                            source_binding_verified=False, physical_existence_proved=False)
            result = solve_affine_rms(p, axis_weights=(w, 1-w), max_faces=max_faces,
                                     max_rational_bits=max_rational_bits)
            events.append(dict(axis_weights=(w, 1-w), status=result['status'], faces_visited=result['faces_visited']))
            cert = result['certificate']
            if cert and (cert['affine_relaxation_excluded'] or cert['affine_witness_compatible']):
                return dict(status='affine_relaxation_excluded' if cert['affine_relaxation_excluded'] else 'affine_witness_compatible',
                            events=tuple(events), certificate=cert,
                            source_binding_verified=False, physical_existence_proved=False)
    return dict(status='unresolved', reason='weight_schedule_exhausted', events=tuple(events), certificate=None,
                source_binding_verified=False, physical_existence_proved=False)
