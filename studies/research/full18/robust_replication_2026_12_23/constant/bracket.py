"""Bound the best symmetric Hausdorff error for an unordered drawing.

All quantities in mm. A partial receipt proves its printed interval too.
Use budget=None for the mathematical exhaustive algorithm. See README.md.
"""
import argparse
from fractions import Fraction as Q
import json
from math import ceil, isqrt
from pathlib import Path

from research.full18.realizability_2026_12_22.engine.problem import encode, number, read_json
from research.full18.window_inverse_2026_12_22 import extent, inverse, solve


def _setup(points, gap, k):
    p, g, data = inverse._setup(points, gap)
    if g <= 0 or type(k) is not int or not 1 <= k <= 3:
        raise ValueError("expected positive gap in mm and at_most in 1..3")
    header = dict(format="constant_rate_bracket_v1", input_sha256=data["input_sha256"],
                  gap_mm=str(g), at_most=k)
    return p, g, header


def _initial(p, gap):
    # Translation of the documented strict one-wedge stationary spot to
    # the bounding-box center. Round radius up by < gap/16, exactly.
    a, b = ((max(axis) + min(axis))/2 for axis in zip(*p))
    r2 = max((x-a)**2 + (y-b)**2 for x, y in p)
    scale = r2.denominator * ceil(16/gap)
    square = r2.numerator * (scale**2 // r2.denominator)
    radius = Q(isqrt(square-1)+1, scale) if square else Q(0)
    w = extent.stationary(p, radius)
    if w is None:
        raise ArithmeticError("failed to certify enclosing disk")
    return radius, w


def _upper(checked, w):
    # Some proof formats carry a sharper bound than the threshold used
    # to generate the proof. Keep that threshold separately for replay.
    if w["kind"] == "inner_v1":
        value = number(w["receipt"]["upper_mm"])
    elif w["kind"] == "continuous_v1":
        value = number(w["upper_mm"])
    else:
        value = checked
    if not 0 <= value <= checked:
        raise ArithmeticError("bad witness bound")
    return value


def _receipt(header, lower, exclusion, checked, witness):
    upper = _upper(checked, witness)
    width = upper - lower
    if width < 0:
        raise ArithmeticError("conflicting endpoints")
    return dict(header, status="CERTIFIED" if width <= Q(header["gap_mm"]) else "PARTIAL",
                lower_mm=str(lower), upper_mm=str(upper), width_mm=str(width),
                checked_mm=str(checked), exclusion=exclusion, witness=witness)


def verify(points, gap, at_most, receipt):
    """Replay only the endpoint proofs. Both CERTIFIED and PARTIAL can verify."""
    try:
        p, _, h = _setup(points, gap, at_most)
        lower = number(receipt["lower_mm"])
        checked = number(receipt["checked_mm"])
        w, no = receipt["witness"], receipt["exclusion"]
        if lower < 0 or checked < 0 or not 1 <= w["count"] <= at_most:
            return False
        if no is None:
            if lower != 0:
                return False
        elif inverse._check_lower(p, lower, no) <= at_most:
            return False
        if not inverse._check_upper(p, checked, w):
            return False
        return encode(receipt) == encode(_receipt(h, lower, no, checked, w))
    except (KeyError, ValueError, ArithmeticError, TypeError, IndexError, AttributeError):
        return False


def approximate(points, gap, at_most=3, *, budget=128, seed=None):
    """Certify L <= infimum <= U with a scanner at U.

    A total parameter-box budget (None for exhaustive search) is shared by
    all gap queries. On UNKNOWN retain the last sound interval. An optional
    seed is a verified window_inverse_2026_12_22.inverse.recover receipt.
    """
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("expected a nonnegative integer budget or None")
    p, g, h = _setup(points, gap, at_most)
    lower, no = Q(0), None
    checked, w = _initial(p, g)
    if seed is not None:
        if not isinstance(seed, dict) or not inverse.verify(p, seed.get("epsilon_mm"), seed):
            raise ValueError("invalid seed for this drawing")
        e = number(seed["epsilon_mm"])
        if inverse._check_lower(p, e, seed["exclusion"]) > at_most:
            lower, no = e, seed["exclusion"]
        candidate = seed["witness"]
        if candidate and candidate["count"] <= at_most and _upper(e, candidate) < checked:
            checked, w = e, candidate
    upper = _upper(checked, w)
    while upper - lower > g:
        third = (upper - lower)/3
        e = lower + third
        # The physical extent bound is separate from solve.decide's
        # zero-box connectedness and one-wedge convexity tests.
        outside = extent.exclude(p, e, at_most)
        if outside:
            lower = e
            no = dict(kind="extent", excludes_through=at_most, receipt=outside)
            continue
        q = solve.decide(p, e, third, at_most, budget=budget)
        if budget is not None:
            budget -= q["visited"]
        if q["status"] == "UNKNOWN":
            break
        if q["status"] == "NO":
            lower = e
            no = dict(kind="outer", excludes_through=at_most, receipt=q)
        elif q["status"] == "YES":
            checked = e + third
            w = dict(kind="inner_v1", count=q["count"], receipt=q)
            upper = _upper(checked, w)
        else:
            raise ArithmeticError("unrecognized gap decision")
    return _receipt(h, lower, no, checked, w)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path, help="JSON list of [x,y] points in mm")
    parser.add_argument("--gap", required=True, help="positive additive error in mm")
    parser.add_argument("--at-most", type=int, choices=(1, 2, 3), default=3)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--budget", type=int, default=128)
    limits.add_argument("--exhaustive", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=Path, help="verified inverse.recover receipt")
    mode.add_argument("--verify", type=Path, help="check a bracket receipt")
    parser.add_argument("--output", type=Path, help="write a new receipt file")
    a = parser.parse_args()
    points = read_json(a.points, decimal=True)
    if a.verify:
        if a.output:
            parser.error("--output requires a new search")
        receipt = read_json(a.verify)
        if not verify(points, a.gap, a.at_most, receipt):
            raise SystemExit("INVALID")
        print("VALID", receipt["status"])
        return
    receipt = approximate(points, a.gap, a.at_most,
                          budget=None if a.exhaustive else a.budget,
                          seed=read_json(a.seed) if a.seed else None)
    if not verify(points, a.gap, a.at_most, receipt):
        raise ArithmeticError("endpoint replay failed")
    if a.output:
        with a.output.open("x", encoding="utf-8") as out:
            json.dump(receipt, out, indent=2)
        print(receipt["status"], receipt["lower_mm"], receipt["upper_mm"], "mm")
    else:
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
