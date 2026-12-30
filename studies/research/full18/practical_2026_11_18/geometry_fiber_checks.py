"""Reproduce projected blind fits and certify both sides of a fixed-optics threshold."""

import argparse
import copy
import json
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter

from geometry_fiber import (
    FULL18,
    GeometryFiber,
    analyze_fiber,
    engine,
    propose,
    verify_fiber_exclusion,
)
from decide_workpiece import read_workpiece
from witness import check


def run():
    records = [
        ("six_decimal", "continuation_2026_10_13/roundtrip_demo/scan_input.json", Q(1, 2000000)),
        (
            "small_radius",
            "certificate_engine/spotcheck/synthetic_fullvector_record.json",
            Q(4, 10**7),
        ),
        ("synchronous", "global_2026_11_18/corotation_scan.json", Q(3072, 10**9)),
    ]
    results = {}
    controls = {}
    for name, path, allowance in records:
        _, pairs, eps = read_workpiece(FULL18 / path, allowance)
        start = perf_counter()
        chart = propose(pairs, eps)
        elapsed = perf_counter() - start
        assert chart is not None
        replay = check(pairs, eps, chart)
        assert replay["status"] == "YES" and Q(replay["max_component_error_upper"]) <= allowance
        if name == "six_decimal":
            fiber_data, fiber_chart = pairs, chart
        results[name] = {
            "input": path,
            "epsilon": str(eps),
            "elapsed_seconds": elapsed,
            "chart": chart,
            "certified_max_error": replay["max_component_error_upper"],
            "max_error_display": replay["max_error_display"],
        }

    # Hold only the fourteen recovered optical settings fixed. All four
    # geometry coordinates remain free on their entire original intervals.
    e = records[0][2]
    fiber = GeometryFiber(fiber_data, fiber_chart, bits=144)
    ordinary = fiber.decide(e)
    lower = Q(ordinary["dual"]["symbolic_validity"]["threshold"])
    upper = e + Q(ordinary["rigorous_upper_violation"])
    assert ordinary["status"] == "YES" and 0 <= upper - lower < Q(1, 10**31)
    above, below = upper + Q(1, 10**25), lower - Q(1, 10**25)
    assert float(above) == float(below)
    start = perf_counter()
    positive = fiber.decide(above)
    positive_seconds = perf_counter() - start
    start = perf_counter()
    negative = fiber.decide(below)
    negative_seconds = perf_counter() - start
    assert positive["status"] == "YES" and negative["status"] == "FIBER_EXCLUDED"
    assert verify_fiber_exclusion(fiber_data, below, fiber_chart, negative)
    assert not verify_fiber_exclusion(fiber_data, above, fiber_chart, negative)
    forged = copy.deepcopy(negative)
    forged["dual"]["weights"][0]["weight"] = "42"
    assert not verify_fiber_exclusion(fiber_data, below, fiber_chart, forged)
    controls["threshold"] = {
        "lower": str(lower),
        "upper": str(upper),
        "display": float(lower),
        "certified_bracket_width": str(upper - lower),
        "width_display": float(upper - lower),
        "above": str(above),
        "below": str(below),
        "gap_display": float(above - below),
        "positive_seconds": positive_seconds,
        "negative_seconds": negative_seconds,
        "above_status": "YES",
        "below_status": "FIBER_EXCLUDED",
        "support_size": negative["dual"]["support_size"],
        "point_replay_bits": positive["witness"]["verification"]["precision_bits"],
    }
    width = Q(1, 10**13)
    box = {k: [Q(fiber_chart[k]) - width, Q(fiber_chart[k]) + width] for k in engine.OPTICAL}
    band = Q(47, 10**8)
    negative_box = analyze_fiber(fiber_data, band, box)
    assert negative_box["status"] == "FIBER_EXCLUDED" and verify_fiber_exclusion(
        fiber_data, band, box, negative_box
    )
    controls["positive_width_optical_box"] = {
        "requested": str(band),
        "optical_halfwidth": str(width),
        "support_size": negative_box["dual"]["support_size"],
    }

    flat = dict.fromkeys(engine.OPTICAL, "0")
    flat.update({f"n{j}": "3/2" for j in (1, 2, 3)})
    constant = [(Q(3, 2), Q(-7, 3))] * 200
    rank_two = analyze_fiber(constant, 0, flat)
    assert rank_two["status"] == "YES" and rank_two["witness"]["max_component_error_upper"] == "0"
    controls["rank_deficient_zero_tolerance"] = "YES"
    return {"observations_only": results, "controls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="also test the four blind collision/slow-motion fixtures",
    )
    args = parser.parse_args()
    result = run()
    if args.stress:
        from boundary_fit_battery import fixture

        result["near_saturated_known_feasible"] = []
        for case in range(4):
            pairs, eps = fixture(case)
            start = perf_counter()
            chart = propose(pairs, eps)
            elapsed = perf_counter() - start
            measured = check(pairs, eps, chart) if chart is not None else {}
            result["near_saturated_known_feasible"].append(
                {
                    "case": case,
                    "elapsed_seconds": elapsed,
                    "verified": measured.get("status") == "YES",
                    "maximum_error_upper": measured.get("max_component_error_upper"),
                }
            )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, item in result["observations_only"].items():
        print(name, item["max_error_display"], item["elapsed_seconds"])
    t = result["controls"]["threshold"]
    print(
        "fixed-optics minimax bracket",
        t["display"],
        "width",
        t["width_display"],
        "above",
        t["above_status"],
        "below",
        t["below_status"],
        "separation",
        t["gap_display"],
    )
