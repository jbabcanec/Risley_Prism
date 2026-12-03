"""Independent exact endpoint replay for the fixed-record ambiguity witness.

Re-evaluates the two exact-dyadic systems with the previously reviewed coupled
interval circuit and compares cached values/guards; exact rational arithmetic
checks every residual and the >.002 separation. Does not import author proof.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FULL = HERE.parents[1]
OLD = FULL / "continuation_2026_10_12" / "curvature_certificate"


def rat(value):
    return Q(value["numerator"], value["denominator"])


def exact(value):
    return Q.from_float(float(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate():
    path = HERE / "ambiguity_certificate.json"
    d = json.loads(path.read_text())
    assert d["status"] == "VALIDATED_AMBIGUITY"
    for name, expected in d["source_sha256"].items():
        assert digest(FULL / name) == expected, name
    original = json.loads((OLD / "passed_certificate.json").read_text())
    assert digest(OLD / "interval_optics_enclosures.npz") == original["input_sha256"]["interval_optics_enclosures.npz"]
    eta = rat(d["observation_allowance"])
    assert eta == Q(1077, 500000000)
    assert rat(d["target_native_accuracy"]) == Q(1, 1000)
    cache = np.load(HERE / "ambiguity_optical_enclosures.npz")
    target = np.load(OLD / "interval_optics_enclosures.npz")
    assert np.array_equal(cache["target_lower"], target["center_value_lo"])
    assert np.array_equal(cache["target_upper"], target["center_value_hi"])
    assert cache["target_lower"].shape == (400,)
    sys.path.insert(0, str(HERE.parent / "global_exclusion"))
    from exterior_interval_optics import evaluate_exterior, PRIOR
    residuals = []
    parameters = []
    for i, point in enumerate(d["points"]):
        theta = cache[f"point_{i}_theta"]
        parameters.append([rat(v) for v in point["theta_exact_dyadics"]])
        assert parameters[-1] == [exact(v) for v in theta]
        assert list(theta) == point["theta_float"]
        assert all(Q(bounds[0]) <= value <= Q(bounds[1]) for value, bounds in zip(parameters[-1], PRIOR))
        optical = evaluate_exterior(theta, Q(0))
        assert optical["prior_containment_exact"]
        assert optical["guards"] == point["physical_guard_minima"]
        assert all(row["lower"] > 0 for row in optical["guards"].values())
        lo, hi = cache[f"point_{i}_value_lower"], cache[f"point_{i}_value_upper"]
        assert np.array_equal(optical["value"].lo, lo)
        assert np.array_equal(optical["value"].hi, hi)
        rows = [max(abs(exact(a) - exact(d)), abs(exact(b) - exact(c)))
                for a, b, c, d in zip(lo, hi, cache["target_lower"], cache["target_upper"])]
        assert len(rows) == 400 and all(v < eta for v in rows)
        bound = max(rows)
        residuals.append(bound)
        assert bound == rat(point["record_distance_upper_exact"])
        assert bound <= exact(point["record_distance_upper_rounded"])
    assert len(parameters) == 2
    distance = abs(parameters[0][17] - parameters[1][17])
    assert distance == rat(d["parameter_separation_exact"])
    assert distance > Q(2, 1000)
    assert distance / 2 == rat(d["minimax_error_lower_exact"])
    pair = max(max(abs(exact(a) - exact(d)), abs(exact(b) - exact(c)))
               for a, b, c, d in zip(cache["point_0_value_lower"], cache["point_0_value_upper"],
                                      cache["point_1_value_lower"], cache["point_1_value_upper"])) / 2
    assert pair == rat(d["midpoint_record_allowance_sufficient_exact"])
    return {
        "schema": "independent-fixed-nominal-record-ambiguity-audit-v1",
        "passed": True,
        "reviewed_certificate_sha256": digest(path),
        "source_code_sha256": digest(Path(__file__)),
        "source_hashes_replayed": d["source_sha256"],
        "two_exact_dyadic_optical_values_and_guards_recomputed": True,
        "prior_and_strict_physical_guards_pass": True,
        "nominal_record_and_all_400_coordinates_unchanged": True,
        "eta_exact": str(eta),
        "two_residual_upper_exact": list(map(str, residuals)),
        "distance_coordinate": "d",
        "distance_exact": str(distance),
        "minimax_error_lower_exact": str(distance / 2),
        "conclusion": "Both original-prior physical systems are compatible with unchanged nominal record at eta=2.154e-6. Since their d separation exceeds .002, any one estimate has error exceeding .001 for at least one of these explanations.",
        "local_box_scope": "The two systems have d=100+/-approximately .001001, hence lie just outside the accepted +/- .001 box. This is an original-prior information limit; not a claim of two systems separated by >.002 lying inside that same box.",
        "separate_midpoint_record_allowance_exact": str(pair),
        "midpoint_is_nominal_record": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE / "audit_ambiguity.json"
    if args.verify:
        assert result == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: two physical points, 800 exact residual endpoint comparisons, minimax separation")
    print("eta", result["eta_exact"], "d separation", float(Q(result["distance_exact"])))


if __name__ == "__main__":
    main()
