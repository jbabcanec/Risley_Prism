"""Generate or independently replay the local-edit cell and partial prior coverage."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from time import perf_counter

from local_projection import FULL18, GEOMETRY, NAMES, S, bound, propose_box_weights, weighted_forms
from local_diameter import U, coverage, diameter_lower, diameter_upper

HERE = Path(__file__).resolve().parent
EPS = Q(1, 2000000)
SOURCE = FULL18 / "continuation_2026_10_13/roundtrip_demo/scan_input.json"


def inputs():
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))["samples"]
    assert all(Q(row["time_exact"]) == Q(i, 20) for i, row in enumerate(rows))
    original = [(Q(row["x"]), Q(row["y"])) for row in rows]
    edited = original.copy()
    edited[97] = (original[97][0] + Q(3, 100000), original[97][1])
    return original, edited


def replay(result, crosscheck=False):
    if not __debug__:
        raise RuntimeError("proof checks require Python assertions enabled")
    original, edited = inputs()
    assert result["epsilon"] == str(EPS)
    center = {k: Q(v) for k, v in result["center"].items()}
    assert all(center[k] == Q(result["upper_chart"][k]) for k in NAMES)
    radii = {k: Q(v) for k, v in result["radii"].items()}
    weights = {int(i): Q(v) for i, v in result["weights"].items()}
    lower = bound(edited, center, radii, weights)
    assert lower == Q(result["certified_cell_error_lower"]) and lower > EPS
    assert bound(original, center, radii, weights) <= EPS
    assert bound(edited, center, radii, {k: -v for k, v in weights.items()}) <= EPS
    narrow = result["narrow_cell"]
    assert all(0 <= Q(narrow["radii"][k]) <= radii[k] for k in NAMES)
    fine = bound(edited, center, narrow["radii"], narrow["weights"])
    assert fine == Q(narrow["error_lower"]) and fine > lower
    from timed_trace import timed_result

    upper = timed_result(
        [Q(k, 20) for k in range(200)], edited, Q(1, 40000), result["upper_chart"], 192
    )
    assert upper["status"] == "YES"
    assert Q(upper["max_component_error_upper"]) <= Q(result["whole_prior_upper"])
    # These prefixes partition disjoint signed-slope shells, apart from faces.
    cover = result["diameter_partition"]
    count = cover["divisions"]
    dlow = diameter_lower(edited, EPS, *cover["rows"])
    assert Q(cover["lower"]) == dlow and cover["signed_wedge_envelope"] == str(U)
    removed = 0
    assert [s["distance_upper"] for s in cover["sections"]] == list(range(75, 201, 25))
    for section in cover["sections"]:
        seen = set()
        for a, b, c in section["excluded_first_two_cells_and_third_prefix"]:
            assert (a, b) not in seen and 1 <= min(a, b, c) and max(a, b, c) <= count
            seen.add((a, b))
            upper = diameter_upper(
                tuple(k * U / count for k in (a, b, c)), section["distance_upper"]
            )
            assert upper is not None and upper < dlow
            removed += c
    assert Q(removed, 6 * count**3) == Q(cover["excluded_envelope_fraction"])
    if crosscheck:
        parity(center, radii, weights)


def parity(center, radii, weights):
    """Compare three interior/boundary points against an independent point tracer."""
    from timed_trace import trace

    f = weighted_forms(center, radii, weights)
    ks = sorted({i // 2 for i in weights})
    for repeat, geom in enumerate(((1, 2, 3, 100), (0, 0, 8, 125), (-1, 1, 5, 150))):
        z = [Q((j + repeat) % 3 - 1) for j in range(len(NAMES))]
        chart = {k: center[k] + radii[k] * v for k, v in zip(NAMES, z)}
        chart.update(dict(zip(("bx", "by", "g", "d"), geom)))
        xyz = [Q(x - c, r) for x, (c, r) in zip(geom, GEOMETRY)]
        val = Q(0)
        err = Q(0)
        for factor, form in zip((1, *xyz), f):
            val += factor * Q(form.c + sum(g * t for g, t in zip(form.g, z)), S)
            err += abs(factor) * Q(form.e, S)
        hits, _ = trace([Q(k, 20) for k in ks], chart, 128)
        lower, upper = Q(0), Q(0)
        for k, row in zip(ks, hits):
            for axis, v in enumerate(row):
                w = weights.get(2 * k + axis, 0)
                lower += min(w * v.lower, w * v.upper)
                upper += max(w * v.lower, w * v.upper)
        assert val - err <= lower <= upper <= val + err


def fit_upper(edited):
    import numpy as np
    from blind_fit import chart, threadpool_limits, tighten_max_error
    from boundary_fit import minimax
    from geometry_fiber import propose
    from witness import check
    from contextlib import nullcontext

    eps = Q(1, 40000)
    c = propose(edited, eps)
    q = {k: float(Q(v)) for k, v in c.items()}
    x = np.r_[
        [20 * np.arctan(q[f"v{i}"]) / np.pi for i in (1, 2, 3)],
        [q[f"r{i}"] for i in (1, 2, 3)],
        [2 * np.arctan(q[f"p{i}"]) for i in (1, 2, 3)],
        [q[f"n{i}"] for i in (1, 2, 3)],
        [q[k] for k in ("d", "g", "tx", "ty", "bx", "by")],
    ]
    y = np.asarray(edited, float).ravel()
    with threadpool_limits(1) if threadpool_limits else nullcontext():
        x = minimax(x, y, steps=70)
        x = tighten_max_error(x, y, steps=20, local=True)
    result = check(edited, eps, chart(x))
    assert result["status"] == "YES"
    return result


def generate():
    _, edited = inputs()
    start = perf_counter()
    witness = fit_upper(edited)
    yes_time = perf_counter() - start
    center = {k: witness["chart"][k] for k in NAMES}
    radii = {k: Q(1, 2500000 if k.startswith("v") else 100000) for k in NAMES}
    start = perf_counter()
    weights = propose_box_weights(edited, center, radii)
    proposal_time = perf_counter() - start
    start = perf_counter()
    lower = bound(edited, center, radii, weights)
    replay_time = perf_counter() - start
    fine = {k: v / 1000 for k, v in radii.items()}
    fine_w = propose_box_weights(edited, center, fine)
    fine_lower = bound(edited, center, fine, fine_w)
    # Try this projection without localization over a rational box containing
    # every native optical point. A crossed root means this node stays open.
    full_center = {k: Q(31, 20) if k.startswith("n") else Q(0) for k in NAMES}
    full_radii = {
        k: {"v": Q(5, 8), "r": U, "p": Q(4, 25), "n": Q(1, 4), "t": Q(47, 100)}[k[0]] for k in NAMES
    }
    try:
        full = str(bound(edited, full_center, full_radii, weights))
    except ArithmeticError as exc:
        full = str(exc)
    start = perf_counter()
    cover = coverage(edited, EPS)
    cover_time = perf_counter() - start
    result = {
        "input": "roundtrip_demo/scan_input.json, x[97] increased by 3/100000",
        "epsilon": str(EPS),
        "status": "PARTIAL_PRIOR_COVERAGE",
        "center": center,
        "center_source": "blindly fitted edited observations only",
        "upper_search_and_verification_seconds": yes_time,
        "upper_chart": witness["chart"],
        "whole_prior_upper": witness["max_component_error_upper"],
        "geometry": "entire original four-coordinate prior",
        "radii": {k: str(v) for k, v in radii.items()},
        "weights": {str(i): str(w) for i, w in weights.items()},
        "certified_cell_error_lower": str(lower),
        "certified_cell_error_lower_display": float(lower),
        "narrow_cell": {
            "radii": {k: str(v) for k, v in fine.items()},
            "weights": {str(i): str(w) for i, w in fine_w.items()},
            "error_lower": str(fine_lower),
        },
        "full_prior_projection_attempt": full,
        "proposal_seconds": proposal_time,
        "cell_bound_seconds": replay_time,
        "diameter_seconds": cover_time,
        "diameter_partition": cover,
    }
    replay(result, crosscheck=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.replay:
        replay(json.loads(args.replay.read_text()), crosscheck=True)
        print("Verified the optical exclusion and all pruned diameter cells.")
    else:
        receipt = generate()
        if args.output:
            args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            receipt["status"],
            receipt["certified_cell_error_lower_display"],
            receipt["diameter_partition"]["excluded_envelope_fraction"],
        )
