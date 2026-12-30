"""Verify one proposed physical scanner against a coupled workpiece record."""

import hashlib
import json
import math
import sys
from fractions import Fraction as Q
from pathlib import Path
from impossibility_checks import circle_error_if_within, flat_prediction

FULL18 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FULL18 / "certificate_engine"))
from engine import MODEL, NAMES, certify, rational
from interval import precision, tan_pi_fraction


def record_digest(pairs):
    payload = [[str(x), str(y)] for x, y in pairs]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def exact_prior(chart, bits):
    """Use rational comparisons at the rational endpoints, including index 1.3."""
    for j in range(1, 4):
        if not Q(13, 10) <= chart[f"n{j}"] <= Q(9, 5):
            return False
    if not (2 <= chart["g"] <= 15 and 50 <= chart["d"] <= 200
            and max(abs(chart["bx"]), abs(chart["by"])) <= 5):
        return False
    with precision(bits):
        for names, a, b in [(("tx", "ty"), 5, 36), (("r1", "r2", "r3"), 1, 10),
                            (("p1", "p2", "p3"), 1, 20), (("v1", "v2", "v3"), 7, 40)]:
            bound = tan_pi_fraction(a, b, bits=bits).lo
            if any(abs(chart[key]) > bound for key in names):
                return False
    return True


def native_display(chart):
    def angles(prefix, factor):
        return [factor * math.atan(float(chart[f"{prefix}{j}"])) for j in range(1,4)]
    return {"rotor_speeds_Hz": angles("v", 20/math.pi),
            "wedge_angles_degrees": angles("r", 180/math.pi),
            "initial_phases_degrees": angles("p", 360/math.pi),
            "glass_indices": [float(chart[f"n{j}"]) for j in range(1,4)],
            "screen_distance": float(chart["d"]), "common_gap": float(chart["g"]),
            "beam_angles_degrees": [math.degrees(math.atan(float(chart[k]))) for k in ("tx", "ty")],
            "source_xy": [float(chart[k]) for k in ("bx", "by")]}


def yes_result(chart, pairs, epsilon, maximum, proof):
    return {"status": "YES", "model": MODEL, "clock": "k/20, k=0..199",
            "observations_sha256": record_digest(pairs), "epsilon": str(epsilon),
            "max_component_error_upper": str(maximum), "max_error_display": float(maximum),
            "certified_slack": str(epsilon-maximum),
            "checked_samples": 200, "checked_scalar_coordinates": 400,
            "chart": {k: str(v) for k, v in chart.items()},
            "scanner_native_approximate": native_display(chart), "verification": proof}


def check(pairs, epsilon, chart):
    """A failed candidate check leaves the workpiece's existence undecided."""
    if set(chart) != set(NAMES):
        raise ValueError("expected all eighteen rational chart coordinates")
    chart = {key: rational(chart[key]) for key in NAMES}
    epsilon = rational(epsilon)
    if epsilon < 0 or len(pairs) != 200 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("expected 200 planar observations and nonnegative epsilon")
    pairs = [tuple(map(rational, pair)) for pair in pairs]
    unknown = {"status": "UNKNOWN", "reason": "candidate has no verified inclusion in the data bands"}
    if not exact_prior(chart, 256):
        return {**unknown, "reason": "candidate could not be certified inside the native prior"}

    # The parallel-face identity can settle exact hits at non-dyadic positions.
    out = flat_prediction(chart)
    if out is not None:
        maximum = max(abs(o-y) for pair in pairs for o, y in zip(out, pair))
        if maximum <= epsilon:
            return yes_result(chart, pairs, epsilon, maximum,
                              {"method": "exact rational parallel-face propagation"})
        return unknown
    circle_error = circle_error_if_within(chart, pairs, epsilon)
    if circle_error is not None:
        return yes_result(chart, pairs, epsilon, circle_error,
                          {"method": "single moving prism, exact rational rotor recurrence"})

    for bits in (96, 192, 256):
        request = {"model": MODEL, "provenance": "point witness for supplied coupled observations",
                   "sampling": {"start": "0", "step": "1/20", "count": 200},
                   "bits": bits, "box": {key: [str(val)]*2 for key, val in chart.items()},
                   "observations": [[str(x), str(y)] for x, y in pairs], "epsilon": str(epsilon)}
        evidence = certify(request)
        if evidence["status"] == "excluded":
            return {**unknown, "candidate_failure": evidence["witness"]}
        samples = evidence["samples"]
        if len(samples) != 200 or any("output" not in row for row in samples):
            continue
        # A singleton on an exact decimal prior face can be widened by dyadic
        # interval conversion. Prior membership was checked before tracing.
        minima = {}
        worst, which = Q(-1), None
        for row, observed in zip(samples, pairs, strict=True):
            for stage in row["stages"]:
                for name, (lo, _) in stage["guards"].items():
                    low = Q(lo)
                    minima[name] = min(low, minima.get(name, low))
            for axis, (interval, y) in enumerate(zip(row["output"], observed, strict=True)):
                err = max(abs(Q(v) - y) for v in interval)
                if err > worst:
                    worst, which = err, [row["sample"], "xy"[axis]]
        if min(minima.values()) > 0 and worst <= epsilon:
            return yes_result(chart, pairs, epsilon, worst,
                              {"method": "outward rational full-vector trace", "precision_bits": bits,
                               "worst_sample_and_axis": which,
                               "strict_guard_lower_bounds": {k: str(v) for k, v in minima.items()}})
    return unknown
