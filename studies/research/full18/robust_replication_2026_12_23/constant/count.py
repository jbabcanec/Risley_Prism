"""Minimum active wedge count at a fixed tolerance or with additive slack."""
from research.full18.realizability_2026_12_22.engine.problem import encode, number
from research.full18.window_inverse_2026_12_22 import extent, inverse, solve
from .bracket import _upper


def _setup(points, epsilon, gap):
    p, t, h = inverse._setup(points, epsilon)
    g = number(gap)
    if g <= 0:
        raise ValueError("expected positive gap")
    return p, t, g, dict(h, format="constant_rate_count_v1", gap_mm=str(g))


def _entry(checked, w):
    return dict(checked_mm=str(checked), upper_mm=str(_upper(checked, w)), witness=w)


def _check(p, cap, entry):
    checked = number(entry["checked_mm"])
    w = entry["witness"]
    return (checked >= 0 and inverse._check_upper(p, checked, w)
            and _upper(checked, w) <= cap and encode(_entry(checked, w)) == encode(entry))


def _result(h, lo, exclusion, at, relaxed):
    hi = at["witness"]["count"] if at else 4
    if not 1 <= lo <= hi <= 4:
        raise ArithmeticError("inconsistent count bounds")
    if lo == hi:
        status = "NO" if lo == 4 else "MINIMUM"
        c = "infinity" if lo == 4 else lo
        relaxed = None
    elif relaxed:
        c = relaxed["witness"]["count"]
        if not 1 <= c <= lo or number(relaxed["upper_mm"]) <= number(h["epsilon_mm"]):
            raise ArithmeticError("invalid slack witness")
        status = "GAP"
    else:
        status, c = "UNKNOWN", None
    return dict(h, status=status, guaranteed_count=c,
                lower_count=lo if lo < 4 else "infinity",
                upper_count=hi if hi < 4 else "infinity",
                exclusion=exclusion, target_witness=at, gap_witness=relaxed)


def verify(points, epsilon, gap, receipt):
    """Check exclusions at epsilon and each scanner at its own proven error."""
    try:
        p, t, g, h = _setup(points, epsilon, gap)
        no = receipt["exclusion"]
        lo = inverse._check_lower(p, t, no)
        at, relaxed = receipt["target_witness"], receipt["gap_witness"]
        if at is not None and not _check(p, t, at):
            return False
        if relaxed is not None and not _check(p, t+g, relaxed):
            return False
        return encode(receipt) == encode(_result(h, lo, no, at, relaxed))
    except (KeyError, ValueError, ArithmeticError, TypeError, IndexError, AttributeError):
        return False


def _inner(q):
    checked = number(q["epsilon_mm"]) + number(q["gap_mm"])
    return _entry(checked, dict(kind="inner_v1", count=q["count"], receipt=q))


def decide(points, epsilon, gap, *, budget=128, seed=None, exact=False):
    """Return exact bounds at t=epsilon and, when proved, m(t+gap) <= c <= m(t).

    The global box budget excludes prefilters and proof replay. None requests
    exhaustive work. exact=True continues after GAP and can run indefinitely
    with no budget limit when t equals an infimum.
    """
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("expected a nonnegative integer budget or None")
    if type(exact) is not bool:
        raise ValueError("expected boolean exact")
    p, t, g, h = _setup(points, epsilon, gap)
    base = inverse.recover(p, t, discover=False)
    no = base["exclusion"]
    lo = inverse._check_lower(p, t, no)
    at = _entry(t, base["witness"]) if base["witness"] else None
    if seed is not None:
        if not inverse.verify(p, t, seed):
            raise ValueError("invalid inverse receipt at requested tolerance")
        first = inverse._check_lower(p, t, seed["exclusion"])
        if first > lo:
            lo, no = first, seed["exclusion"]
        w = seed["witness"]
        if w and (not at or w["count"] < at["witness"]["count"]):
            at = _entry(t, w)
    hi = at["witness"]["count"] if at else 4
    relaxed = None
    if lo < hi:
        static = extent.stationary(p, t+g)
        if static:
            relaxed = _entry(t+g, static)
    d = g
    while lo < hi and (exact or not relaxed):
        outside = solve.decide(p, t, d, lo, budget=budget)
        if budget is not None:
            budget -= outside["visited"]
        if outside["status"] == "UNKNOWN":
            break
        if outside["status"] == "NO":
            no = dict(kind="outer", excludes_through=lo, receipt=outside)
            lo += 1
            d = g
            continue
        candidate = _inner(outside)
        if number(candidate["upper_mm"]) <= t:
            at = candidate
            break
        if not relaxed or (candidate["witness"]["count"], number(candidate["upper_mm"])) < (
                relaxed["witness"]["count"], number(relaxed["upper_mm"])):
            relaxed = candidate
        if not exact or budget == 0:
            break
        # At t=0 the initial direct tests already settled every finite cloud.
        d = min(d, t/2)
        inside = solve.decide(p, t-d, d, lo, budget=budget)
        if budget is not None:
            budget -= inside["visited"]
        if inside["status"] == "YES":
            at = _inner(inside)
            break
        if inside["status"] == "UNKNOWN":
            break
        # NO below t gives no exclusion at t. Keep only the outside proof.
        d /= 2
    return _result(h, lo, no, at, relaxed)
