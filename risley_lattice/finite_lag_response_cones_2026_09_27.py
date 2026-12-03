"""Exact supports of a common-factor response cone; no optical evaluator.

The caller supplies proved bounds.  This module checks their algebraic
consequences, not their provenance or their validity for an optical source.
"""
from fractions import Fraction
import hashlib
import json
from collections.abc import Mapping


SCHEMA = "finite-lag-response-cone-v1"


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError("only exact integers and Fractions are accepted")
    return Fraction(value)


def _interval(value, *, nonnegative=False, positive=False):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("expected a closed interval pair")
    lo, hi = map(_q, value)
    if lo > hi or (nonnegative and lo < 0) or (positive and lo <= 0):
        raise ValueError("invalid interval")
    return lo, hi


def _three(values, **kwargs):
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError("exactly three coordinates are required")
    return tuple(_interval(x, **kwargs) for x in values)


def _plain(value):
    # Tagged scalar types also prevent bool/int aliases in proof replay.
    if isinstance(value, Fraction):
        return ["fraction", value.numerator, value.denominator]
    if type(value) is int:
        return ["integer", value]
    if type(value) is bool:
        return ["boolean", value]
    if value is None or type(value) is str:
        return value
    if isinstance(value, Mapping):
        if any(type(k) is not str for k in value):
            raise ValueError("mapping keys must be strings")
        return {k: _plain(value[k]) for k in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_plain(x) for x in value]
    raise ValueError("unsupported certificate value")


def _fingerprint(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()


def _context(increments, ratio_bounds, factor_bounds, distance_bounds,
             direct_bounds):
    delta = _three(increments)
    ratio = _three(ratio_bounds, nonnegative=True)
    factor = _interval(factor_bounds, positive=True)
    distance = _interval(distance_bounds, positive=True)
    direct = (_three(direct_bounds, nonnegative=True) if direct_bounds is not None
              else tuple((lo * factor[0], hi * factor[1]) for lo, hi in ratio))
    return dict(increments=delta, ratio_bounds=ratio, factor_bounds=factor,
                distance_bounds=distance, direct_bounds=direct)


def response_cone_enclosure(increments, ratio_bounds, factor_bounds,
                            distance_bounds, *, direct_bounds=None):
    """Enclose d*sum(b_j*delta_j), exactly over the stated relaxation.

    delta lies in `increments`; d lies in `distance_bounds`; H lies in
    `factor_bounds`; direct_lo_j <= b_j <= direct_hi_j and
    ratio_lo_j*H <= b_j <= ratio_hi_j*H.  All b_j are nonnegative.
    The H and b variables remain correlated.  No observations are inputs.
    """
    ctx = _context(increments, ratio_bounds, factor_bounds, distance_bounds,
                   direct_bounds)
    out = dict(schema=SCHEMA, kind="increments", context=ctx,
               context_sha256=_fingerprint(ctx), source_binding_verified=False)
    hlo, hhi = ctx["factor_bounds"]
    impossible = False
    for (lo, hi), (lower, upper) in zip(ctx["ratio_bounds"], ctx["direct_bounds"]):
        if hi == 0:
            impossible |= lower > 0
        else:
            hlo = max(hlo, lower / hi)
        if lo > 0:
            hhi = min(hhi, upper / lo)
    if impossible or hlo > hhi:
        out.update(status="inconsistent_hypotheses", factor_interval=None,
                   candidates=(), normalized_range=None, enclosure=None,
                   lower_witness=None, upper_witness=None)
        return out

    points = {hlo, hhi}
    for (lo, hi), (lower, upper) in zip(ctx["ratio_bounds"], ctx["direct_bounds"]):
        for numerator, denominator in ((lower, lo), (upper, hi)):
            if denominator:
                point = numerator / denominator
                if hlo <= point <= hhi:
                    points.add(point)
    points = tuple(sorted(points))
    lower_choices, upper_choices = [], []
    for factor in points:
        columns = tuple((max(lower, lo * factor), min(upper, hi * factor))
                        for (lo, hi), (lower, upper)
                        in zip(ctx["ratio_bounds"], ctx["direct_bounds"]))
        assert all(lo <= hi for lo, hi in columns)
        low_b = tuple(bounds[0 if delta[0] >= 0 else 1]
                      for bounds, delta in zip(columns, ctx["increments"]))
        high_b = tuple(bounds[1 if delta[1] >= 0 else 0]
                       for bounds, delta in zip(columns, ctx["increments"]))
        low_delta = tuple(x[0] for x in ctx["increments"])
        high_delta = tuple(x[1] for x in ctx["increments"])
        lower_choices.append((sum(b * x for b, x in zip(low_b, low_delta)),
                              factor, low_b, low_delta))
        upper_choices.append((sum(b * x for b, x in zip(high_b, high_delta)),
                              factor, high_b, high_delta))
    low = min(lower_choices)
    high = max(upper_choices)
    dlo, dhi = ctx["distance_bounds"]
    low_d = dlo if low[0] >= 0 else dhi
    high_d = dhi if high[0] >= 0 else dlo

    def witness(choice, d):
        value, factor, b, delta = choice
        return dict(factor=factor, columns=b, increments=delta, distance=d,
                    value=d * value)

    out.update(status="ready", factor_interval=(hlo, hhi), candidates=points,
               normalized_range=(low[0], high[0]),
               enclosure=(low_d * low[0], high_d * high[0]),
               lower_witness=witness(low, low_d), upper_witness=witness(high, high_d))
    return out


def verify_response_cone(increments, ratio_bounds, factor_bounds, distance_bounds,
                         certificate, *, direct_bounds=None):
    """Rebuild against caller-owned bounds; malformed certificates fail closed."""
    try:
        actual = response_cone_enclosure(increments, ratio_bounds, factor_bounds,
                                         distance_bounds, direct_bounds=direct_bounds)
        return _plain(actual) == _plain(certificate)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return False


def shared_rotor_enclosure(amplitude_bounds, common_increment_bounds,
                           mismatch_bounds, ratio_bounds, factor_bounds,
                           distance_bounds, *, direct_bounds=None):
    """Preserve delta_j=A_j*c+e_j with one shared c, including exact returns.

    The two c endpoints suffice: for fixed remaining variables the objective
    is affine in c.  These are abstract relaxation witnesses, not states.
    """
    amplitude = _three(amplitude_bounds)
    common = _interval(common_increment_bounds)
    mismatch = _three(mismatch_bounds)
    endpoint_proofs = []
    for c in dict.fromkeys(common):
        increments = tuple((min(a[0] * c, a[1] * c) + e[0],
                            max(a[0] * c, a[1] * c) + e[1])
                           for a, e in zip(amplitude, mismatch))
        endpoint_proofs.append(response_cone_enclosure(
            increments, ratio_bounds, factor_bounds, distance_bounds,
            direct_bounds=direct_bounds))
    first = endpoint_proofs[0]["context"]
    ctx = dict(amplitude_bounds=amplitude, common_increment_bounds=common,
               mismatch_bounds=mismatch, ratio_bounds=first["ratio_bounds"],
               factor_bounds=first["factor_bounds"],
               distance_bounds=first["distance_bounds"],
               direct_bounds=first["direct_bounds"])
    ready = all(p["status"] == "ready" for p in endpoint_proofs)
    return dict(schema=SCHEMA, kind="shared_rotor", context=ctx,
                context_sha256=_fingerprint(ctx), source_binding_verified=False,
                status="ready" if ready else "inconsistent_hypotheses",
                endpoint_certificates=tuple(endpoint_proofs),
                enclosure=(min(p["enclosure"][0] for p in endpoint_proofs),
                           max(p["enclosure"][1] for p in endpoint_proofs))
                if ready else None)


def verify_shared_rotor(amplitude_bounds, common_increment_bounds, mismatch_bounds,
                         ratio_bounds, factor_bounds, distance_bounds, certificate,
                         *, direct_bounds=None):
    try:
        actual = shared_rotor_enclosure(
            amplitude_bounds, common_increment_bounds, mismatch_bounds,
            ratio_bounds, factor_bounds, distance_bounds, direct_bounds=direct_bounds)
        return _plain(actual) == _plain(certificate)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return False
