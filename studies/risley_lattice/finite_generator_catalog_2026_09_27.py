"""Conditional finite-lattice generator selection; exact generic arithmetic.

No optical model or spectral extractor is imported. Optical completeness,
alias separation and error provenance are caller-owned, unverified premises.
"""
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
import json

GAP = F(3, 22400)


def _q(x):
    if isinstance(x, bool) or not isinstance(x, (int, F)):
        raise ValueError('exact integer or Fraction required')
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
    if type(x) is tuple:
        return ['tuple', [_tag(v) for v in x]]
    if type(x) is list:
        return ['list', [_tag(v) for v in x]]
    if type(x) is dict and all(type(k) is str for k in x):
        return {k: _tag(x[k]) for k in sorted(x)}
    raise ValueError('unsupported certificate value')


def _digest(x):
    return sha256(json.dumps(_tag(x), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def circular_distance(a, b, period):
    a, b, period = map(_q, (a, b, period))
    if period <= 0:
        raise ValueError('positive period required')
    delta = (a-b) % period
    return min(delta, period-delta)


def select_generators(catalog, *, degree, separation, frequency_error,
                      sample_rate=20, max_combinations=100000):
    """Select three generators only conditionally on the note's full premises.

    Catalog entries: (unique string ID, rational sampled frequency,
    rational magnitude lower bound, rational magnitude upper bound).
    """
    if type(degree) is not int or degree < 1:
        raise ValueError('positive lattice degree required')
    if type(max_combinations) is not int or max_combinations < 1:
        raise ValueError('positive combination resource cap required')
    separation, error, fs = map(_q, (separation, frequency_error, sample_rate))
    if separation <= 0 or error < 0 or fs <= 0 or separation > fs/2:
        raise ValueError('invalid separation, frequency error or sample rate')
    if not isinstance(catalog, (list, tuple)):
        raise ValueError('catalog sequence required')
    rows = []
    for row in catalog:
        if not isinstance(row, (list, tuple)) or len(row) != 4 or type(row[0]) is not str:
            raise ValueError('invalid catalog row')
        ident, freq, lower, upper = row[0], *map(_q, row[1:])
        if lower < 0 or upper < lower:
            raise ValueError('invalid magnitude interval')
        rows.append((ident, freq, lower, upper))
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('duplicate catalog identifier')
    context = dict(catalog=tuple(rows), degree=degree, separation=separation,
                   frequency_error=error, sample_rate=fs, max_combinations=max_combinations)
    out = dict(schema='finite-generator-catalog-v13', context=context,
               context_sha256=_digest(context), relative_gap=GAP, selections=[],
               source_binding_verified=False, physical_order_identified=False,
               actual_optical_recovery_proved=False)
    threshold = (degree+1)*error
    if separation <= 2*threshold:
        out.update(status='unresolved', reason='alias separation margin unproved')
    else:
        remaining = [r for r in rows if circular_distance(r[1], 0, fs) > error]
        out['dc_removed'] = tuple(r[0] for r in rows if r not in remaining)
        chosen = []
        for _ in range(3):
            if not remaining:
                out.update(status='unresolved', reason='fewer than three visible generators')
                break
            candidate = max(remaining, key=lambda r: r[2])
            upper = max(r[3] for r in remaining)
            surplus = candidate[2]-(1-GAP)*upper
            if surplus <= 0:
                out.update(status='unresolved', reason='amplitude margin unproved')
                break
            chosen.append(candidate)
            out['selections'].append(dict(id=candidate[0], frequency=candidate[1],
                                          magnitude_lower=candidate[2], remaining_upper=upper,
                                          strict_surplus=surplus))
            if len(chosen) == 3:
                out.update(status='conditional_complete', reason='three conditional generator selections')
                break
            if (2*degree+1)**len(chosen) > max_combinations:
                out.update(status='unresolved', reason='integer combination resource cap')
                break
            combinations = [sum(F(k)*r[1] for k, r in zip(coeffs, chosen))
                            for coeffs in product(range(-degree, degree+1), repeat=len(chosen))
                            if sum(abs(k) for k in coeffs) <= degree]
            remaining = [r for r in remaining if all(
                circular_distance(r[1], value, fs) > threshold for value in combinations)]
    out['certificate_sha256'] = _digest(out)
    return out


def verify_generator_selection(catalog, certificate, **kwargs):
    try:
        expected = select_generators(catalog, **kwargs)
        return certificate == expected and _digest(certificate) == _digest(expected)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False
