"""Exact generic missing-amplitude witnesses and conditional partial catalogs.

No optical model, data or evaluator is imported. Source, tail, regional matrix,
and individual detected-line correspondence are expressly unverified premises.
Complex rational scalars are pairs (real, imaginary).
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import isqrt
import json

GAP = F(3, 22400)
ZERO = (F(0), F(0))


def _q(x):
    if type(x) not in (int, F):
        raise ValueError('exact rational required')
    return F(x)


def _tag(x):
    if type(x) is F:
        return ['rational', x.numerator, x.denominator]
    if type(x) is bool:
        return ['boolean', x]
    if type(x) is int:
        return ['integer', x]
    if x is None or type(x) is str:
        return x
    if type(x) in (tuple, list):
        return [type(x).__name__, [_tag(v) for v in x]]
    if type(x) is dict and all(type(k) is str for k in x):
        return {k: _tag(x[k]) for k in sorted(x)}
    raise ValueError('unsupported certificate value')


def _digest(x):
    return sha256(json.dumps(_tag(x), sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest()


def _finish(out):
    out['certificate_sha256'] = _digest(out)
    return out


def _base(schema, context):
    return dict(schema=schema, context=context, context_sha256=_digest(context),
                source_binding_verified=False, actual_optical_recovery_proved=False)


def _z(x):
    if type(x) in (int, F):
        return (_q(x), F(0))
    if type(x) not in (tuple, list) or len(x) != 2:
        raise ValueError('rational complex pair required')
    return tuple(map(_q, x))


def _add(a, b):
    return (a[0]+b[0], a[1]+b[1])


def _neg(a):
    return (-a[0], -a[1])


def _mul(a, b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])


def _conj(a):
    return (a[0], -a[1])


def _norm2(a):
    return a[0]*a[0]+a[1]*a[1]


def _inner(a, b):
    ans = ZERO
    for x, y in zip(a, b):
        ans = _add(ans, _mul(_conj(x), y))
    return ans


def sqrt_upper(x, bits=64):
    """Exact rational square root when possible, otherwise dyadic upper sqrt."""
    x = _q(x)
    if x < 0 or type(bits) is not int or not 1 <= bits <= 4096:
        raise ValueError('nonnegative radicand and bits in 1..4096 required')
    rn, rd = isqrt(x.numerator), isqrt(x.denominator)
    if rn*rn == x.numerator and rd*rd == x.denominator:
        return F(rn, rd)
    scale = 1 << bits
    floor = isqrt(x.numerator*scale*scale // x.denominator)
    if floor*floor*x.denominator < x.numerator*scale*scale:
        floor += 1
    return F(floor, scale)


def _matrix(matrix):
    if type(matrix) not in (list, tuple) or not matrix:
        raise ValueError('nonempty matrix required')
    if any(type(row) not in (list, tuple) or not row for row in matrix):
        raise ValueError('nonempty matrix rows required')
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError('rectangular matrix required')
    return tuple(tuple(_z(v) for v in row) for row in matrix)


def _hermitian_psd(matrix):
    """Exact nonnegative-pivot Schur elimination, including zero pivots."""
    a = [list(row) for row in matrix]
    pivots = []
    for k in range(len(a)):
        p = a[k][k]
        if p[1] or p[0] < 0:
            return False, tuple(pivots)
        pivots.append(p[0])
        if not p[0]:
            if any(a[k][j] != ZERO for j in range(k+1, len(a))):
                return False, tuple(pivots)
            continue
        for i in range(k+1, len(a)):
            for j in range(i, len(a)):
                v = _mul(a[i][k], a[k][j])
                a[i][j] = _add(a[i][j], (-v[0]/p[0], -v[1]/p[0]))
                a[j][i] = _conj(a[i][j])
    return True, tuple(pivots)


def residual_frame_cap(matrix, *, residual_energy_upper, error_energy_upper,
                       transport_energy_upper=0, frame_squared_lower,
                       bits=64, max_work=1000000):
    """Check V*V >= sigma^2 I and bound every residual coefficient.

    Premise: r=V*b+e up to the stated transport; ||r|| and ||e|| have
    the supplied bounds. For a partial fit, an omitted coefficient equals b_j.
    This verifies only the supplied rational matrix, not a physical cell.
    """
    v = _matrix(matrix)
    residual, error, transport, sigma2 = map(_q, (
        residual_energy_upper, error_energy_upper, transport_energy_upper,
        frame_squared_lower))
    if min(residual, error, transport) < 0 or sigma2 <= 0:
        raise ValueError('nonnegative energy bounds and positive frame floor required')
    sqrt_upper(F(0), bits)
    if type(max_work) is not int or max_work < 0:
        raise ValueError('nonnegative work cap required')
    ctx = dict(matrix=v, residual_energy_upper=residual, error_energy_upper=error,
               transport_energy_upper=transport, frame_squared_lower=sigma2,
               bits=bits, max_work=max_work)
    out = _base('residual-frame-cap-v14', ctx)
    n, q = len(v), len(v[0])
    if q > n:
        out.update(status='unresolved', reason='more retained columns than samples')
    elif n*q*q+q*q*q > max_work:
        out.update(status='unresolved', reason='exact matrix work cap')
    else:
        cols = tuple(tuple(v[k][j] for k in range(n)) for j in range(q))
        gram = [[_inner(cols[i], cols[j]) for j in range(q)] for i in range(q)]
        for i in range(q):
            gram[i][i] = _add(gram[i][i], (-sigma2, F(0)))
        good, pivots = _hermitian_psd(gram)
        out['schur_pivots'] = pivots
        if good:
            out.update(status='certified_generic_bound',
                       amplitude_upper=sqrt_upper((residual+error+transport)**2/sigma2, bits),
                       reason='actual rational sampling matrix passed exact PSD replay')
        else:
            out.update(status='unresolved', reason='proposed frame floor not certified')
    return _finish(out)


def functional_missing_cap(matrix, functional, residual, *, generator,
                           error_energy_upper, coefficient_uppers=None,
                           bits=64, max_work=1000000):
    """Exact residual-functional witness, allowing nuisance aliases/leakage.

    Premise r=V*b+e, ||e||<=error. The returned cap concerns |b_generator|.
    coefficient_uppers bound residual coefficients, not blindly original ones.
    An upper may be None only where its exact functional leakage is zero.
    """
    v = _matrix(matrix)
    w, r = tuple(map(_z, functional)), tuple(map(_z, residual))
    n, q = len(v), len(v[0])
    if len(w) != n or len(r) != n or type(generator) is not int or not 0 <= generator < q:
        raise ValueError('functional/residual dimensions and generator index required')
    error = _q(error_energy_upper)
    if error < 0:
        raise ValueError('nonnegative error bound required')
    if coefficient_uppers is None:
        caps = (None,)*q
    else:
        caps = tuple(None if x is None else _q(x) for x in coefficient_uppers)
        if len(caps) != q or any(x is not None and x < 0 for x in caps):
            raise ValueError('one nonnegative or absent cap per column required')
    sqrt_upper(F(0), bits)
    if type(max_work) is not int or max_work < 0:
        raise ValueError('nonnegative work cap required')
    ctx = dict(matrix=v, functional=w, residual=r, generator=generator,
               error_energy_upper=error, coefficient_uppers=caps,
               bits=bits, max_work=max_work)
    out = _base('functional-missing-cap-v14', ctx)
    if n*(q+2) > max_work:
        out.update(status='unresolved', reason='exact functional work cap')
        return _finish(out)
    correlations = tuple(_inner(w, tuple(row[j] for row in v)) for j in range(q))
    target2 = _norm2(correlations[generator])
    out['column_correlations'] = correlations
    if target2 == 0:
        out.update(status='unresolved', reason='zero generator response in functional')
    elif any(j != generator and correlations[j] != ZERO and caps[j] is None for j in range(q)):
        out.update(status='unresolved', reason='uncapped nuisance leakage')
    else:
        residual_term = sqrt_upper(_norm2(_inner(w, r)), bits)
        error_term = sqrt_upper(sum(_norm2(x) for x in w), bits)*error
        leakage = sum(sqrt_upper(_norm2(correlations[j]), bits)*caps[j]
                      for j in range(q) if j != generator and correlations[j] != ZERO)
        numerator = residual_term+error_term+leakage
        out.update(status='certified_generic_bound', residual_term=residual_term,
                   error_term=error_term, leakage_term=leakage,
                   amplitude_upper=sqrt_upper(numerator*numerator/target2, bits),
                   reason='exact residual functional replay')
    return _finish(out)


def _distance(a, b, period):
    v = (a-b) % period
    return min(v, period-v)


def _frequency_lifts(freq, error, period, prior):
    lo, hi = prior
    left = (lo-freq-error)/period
    right = (hi-freq+error)/period
    first = -((-left.numerator)//left.denominator)
    last = right.numerator//right.denominator
    return tuple((max(lo, freq-error+k*period), min(hi, freq+error+k*period))
                 for k in range(first, last+1))


def select_partial_generators(catalog, *, degree, separation, frequency_error,
                              missing_generator_upper, sample_rate=20,
                              frequency_prior=(-F(7, 2), F(7, 2)),
                              distance_prior=(50, 200), sine_cap=F(31, 250),
                              max_combinations=100000):
    """Conditional selections and compact union retaining all missing branches.

    Each catalog entry is individually matched to a distinct order-K label;
    completeness is NOT required. All omitted physical generators have the
    supplied upper cap. Full-label separation remains a separate premise.
    None for the missing cap, bad separation or resource refusal never excludes.
    """
    if type(degree) is not int or degree < 1:
        raise ValueError('positive lattice degree required')
    if type(max_combinations) is not int or max_combinations < 0:
        raise ValueError('nonnegative combination cap required')
    sep, error, fs, acap = map(_q, (separation, frequency_error, sample_rate, sine_cap))
    gamma = None if missing_generator_upper is None else _q(missing_generator_upper)
    nprior, dprior = tuple(map(_q, frequency_prior)), tuple(map(_q, distance_prior))
    if len(nprior) != 2 or len(dprior) != 2 or nprior[0] > nprior[1] or not 0 < dprior[0] <= dprior[1]:
        raise ValueError('ordered frequency and positive distance priors required')
    if sep < 0 or error < 0 or fs <= 0 or sep > fs/2 or not 0 < acap < 1 or (gamma is not None and gamma < 0):
        raise ValueError('invalid scalar premise')
    rows = []
    if type(catalog) not in (list, tuple):
        raise ValueError('catalog sequence required')
    for row in catalog:
        if type(row) not in (list, tuple) or len(row) != 4 or type(row[0]) is not str:
            raise ValueError('invalid catalog row')
        name, freq, lo, hi = row[0], *map(_q, row[1:])
        if lo < 0 or hi < lo:
            raise ValueError('ordered nonnegative magnitude interval required')
        rows.append((name, freq, lo, hi))
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('duplicate catalog identifier')
    ctx = dict(catalog=tuple(rows), degree=degree, separation=sep, frequency_error=error,
               missing_generator_upper=gamma, sample_rate=fs, frequency_prior=nprior,
               distance_prior=dprior, sine_cap=acap, max_combinations=max_combinations)
    out = _base('partial-generator-catalog-v14', ctx)
    out.update(relative_gap=GAP, selections=[], physical_order_identified=False,
               all_other_physical_coordinates_retained=True)
    threshold = (degree+1)*error
    if gamma is None or sep <= 2*threshold:
        out.update(status='unresolved', reason='missing cap or all-label separation unproved',
                   candidate_cover=dict(unrestricted_all_three=True, frequency_prior=nprior,
                                        sine_cap=acap, distance_prior=dprior))
        return _finish(out)
    remaining = [r for r in rows if _distance(r[1], F(0), fs) > error]
    out['dc_removed'] = tuple(r[0] for r in rows if r not in remaining)
    chosen = []
    reason = 'amplitude margin unproved'
    for _ in range(3):
        if not remaining:
            reason = 'all unselected generators covered by weak branch'
            break
        candidate = max(remaining, key=lambda r: r[2])
        upper = max(gamma, max(r[3] for r in remaining))
        surplus = candidate[2]-(1-GAP)*upper
        if surplus <= 0:
            break
        chosen.append(candidate)
        remaining = [r for r in remaining if r[0] != candidate[0]]
        out['selections'].append(dict(id=candidate[0], frequency=candidate[1],
                                     magnitude_lower=candidate[2], comparison_upper=upper,
                                     strict_surplus=surplus,
                                     native_frequency_intervals=_frequency_lifts(candidate[1], error, fs, nprior)))
        if len(chosen) == 3:
            reason = 'three conditional generator selections'
            break
        if (2*degree+1)**len(chosen) > max_combinations:
            reason = 'integer combination resource cap; unpruned superset retained'
            break
        combinations = [sum(F(k)*r[1] for k, r in zip(coeffs, chosen))
                        for coeffs in product(range(-degree, degree+1), repeat=len(chosen))
                        if sum(abs(k) for k in coeffs) <= degree]
        remaining = [r for r in remaining if all(
            _distance(r[1], value, fs) > threshold for value in combinations)]
    alternatives = tuple(dict(id=r[0], native_frequency_intervals=_frequency_lifts(r[1], error, fs, nprior))
                         for r in remaining if _frequency_lifts(r[1], error, fs, nprior))
    out.update(status='conditional_complete' if len(chosen) == 3 else 'conditional_candidate_cover',
               reason=reason,
               candidate_cover=dict(unrestricted_all_three=False,
                   selected_generator_ids=tuple(r[0] for r in chosen),
                   selected_assignments='all injections into the three physical prism slots',
                   unselected_slots=3-len(chosen), detected_alternatives=alternatives,
                   weak_branch=dict(weighted_sine_upper=F(400, 3)*gamma,
                                    absolute_sine_upper=min(acap, F(400, 3)*gamma/dprior[0]),
                                    frequency_prior=nprior, distance_prior=dprior,
                                    retains_zero_wedges=True),
                   unselected_rule='each unselected slot: one detected alternative OR weak branch'))
    return _finish(out)


def verify_partial_generator_selection(catalog, certificate, **kwargs):
    try:
        expected = select_partial_generators(catalog, **kwargs)
        return certificate == expected and _digest(certificate) == _digest(expected)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False


def verify_residual_frame_cap(matrix, certificate, **kwargs):
    try:
        expected = residual_frame_cap(matrix, **kwargs)
        return certificate == expected and _digest(certificate) == _digest(expected)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False


def verify_functional_missing_cap(matrix, functional, residual, certificate, **kwargs):
    try:
        expected = functional_missing_cap(matrix, functional, residual, **kwargs)
        return certificate == expected and _digest(certificate) == _digest(expected)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False
