"""Exact replay of a proposed setting with the existing stock verifier.

The certified solver proposes a setting in floating point. Acceptance is this replay:
yes_guarantee_2026_11_18/stock.stock_result traces the exact rational chart at every exact
timestamp with outward-rounded arithmetic and checks every coordinate band and face aperture.
"""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

FULL18 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL18 / "yes_guarantee_2026_11_18"))
import stock                                                  # noqa: E402


def to_chart(native, tc):
    """Stock chart (exact rationals) from native parameters whose rotor angles are given at tc."""
    native = np.asarray(native, dtype=float)
    out = {}
    for j in range(3):
        f, p, r = native[j], native[3 + j], native[6 + j]
        angle = p - 2 * np.pi * f * tc                   # rotor angle at t = 0
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        if abs(angle) > np.pi / 2:                       # other half turn: flip the slope sign
            angle = angle - np.pi if angle > 0 else angle + np.pi
            r = -r
        out[f"v{j + 1}"] = Fraction(float(np.tan(np.pi * f / 20)))
        out[f"p{j + 1}"] = Fraction(float(np.tan(angle / 2)))
        out[f"r{j + 1}"] = Fraction(float(r))
        out[f"n{j + 1}"] = Fraction(151509, 100000)
    for name, value in zip(("tx", "ty", "bx", "by", "g", "d"), native[9:15]):
        out[name] = Fraction(float(value))
    return out


def replay(times, pairs, eps, native, tc, profile="triple"):
    """True if the exact verifier accepts the setting on the exact workpiece."""
    chart = to_chart(native, tc)
    result = stock.stock_result(list(times), [tuple(p) for p in pairs], eps, chart, profile)
    return result is not None and result.get("status") == "YES"
