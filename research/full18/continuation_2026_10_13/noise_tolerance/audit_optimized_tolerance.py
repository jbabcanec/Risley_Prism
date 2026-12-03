"""Replay full-box projected bounds, then independently certify new noise tolerance.

The unchanged October 12 compiler recomputes K from its hashed optical caches
and the newly frozen dyadic C. Exact rational final checks below are independent
of the projection-design script and its floating resolvent proposal. The old
unclipped self-map test fails: this certificate uses the coordinate-clamped map.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "continuation_2026_10_12" / "curvature_certificate"


def exact(value):
    return Q.from_float(float(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decimal(value, digits=24, upper=False):
    unit = 10**digits
    integer = value.numerator * unit // value.denominator
    if upper and Q(integer, unit) < value:
        integer += 1
    return f"{integer // unit}.{integer % unit:0{digits}d}"


def solve(matrix, rhs):
    n = len(rhs)
    aug = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for col in range(n):
        pivot = next(i for i in range(col, n) if aug[i][col] != 0)
        aug[pivot], aug[col] = aug[col], aug[pivot]
        scale = aug[col][col]
        aug[col] = [value / scale for value in aug[col]]
        for row in range(n):
            if row != col:
                scale = aug[row][col]
                aug[row] = [a - scale * b for a, b in zip(aug[row], aug[col])]
    assert all(aug[i][j] == int(i == j) for i in range(n) for j in range(n))
    return [row[-1] for row in aug]


def evaluate():
    oldpath = OLD / "passed_certificate.json"
    old = json.loads(oldpath.read_text())
    assert old["passes"] is True and old["scale_exact"] == "1/1000"
    assert old["eta_exact"] == "1/100000000"
    for name, expected in old["input_sha256"].items():
        assert digest(OLD / name) == expected, name
    path = HERE / "projection_noise_blend_1.json"
    d = json.loads(path.read_text())
    projection_path = HERE / "projection_noise_blend_1.npz"
    assert digest(projection_path) == d["projection_sha256"]
    assert digest(OLD / "taylor_certificate.py") == d["verifier_source_sha256"]
    assert digest(HERE / "projection_noise_only.py") == d["design_source_sha256"]
    assert d["scale_exact"] == "1/1000" and d["radial_order"] == 3
    assert d["coordinate_order"] == old["coordinate_order"]
    assert not d["contraction_weights_change_domain"]
    C = np.load(projection_path)["C"]
    assert C.shape == (18, 400) and np.isfinite(C).all()

    # Optical derivatives are not recomputed. Signed C contractions of the
    # original, full-box validated derivatives are recomputed, preserving every
    # center inverse defect, polynomial coefficient, and full-box radial tail.
    sys.path.insert(0, str(OLD))
    from taylor_certificate import evaluate as project_bounds
    replay = project_bounds(C, 3)
    for key in ("Z", "L", "noise", "quadratic_image", "cubic_image",
                "quartic_image", "tail_image", "selfmap_rows", "derivative_majorant"):
        assert np.array_equal(replay[key], np.asarray(d[key])), key
    assert not replay["passes"] and not d["passes"]
    assert d["selfmap_max"] > 1  # Failure is retained, never relabelled as pass.

    L = [sum(abs(exact(v)) for v in row) for row in C]
    K = [[exact(v) for v in row] for row in d["derivative_majorant"]]
    w = [exact(v) for v in d["weights"]]
    q = exact(d["q_upper"])
    assert all(v > 0 for v in w) and 0 <= q < 1
    assert all(v >= 0 for row in K for v in row)
    for i in range(18):
        assert L[i] <= exact(d["L"][i])
        assert sum(K[i][j] * w[j] for j in range(18)) <= q * w[i]
    A = [[Q(i == j) - K[i][j] for j in range(18)] for i in range(18)]
    M = solve(A, L)
    assert all(v > 0 for v in M)
    assert all(M[i] == L[i] + sum(K[i][j] * M[j] for j in range(18)) for i in range(18))
    maximum = max(M)
    threshold = 1 / maximum
    safe = Q(49, 50000000)
    assert safe < threshold
    assert all(safe * m < 1 for m in M)
    finalpath = HERE / "projection_certificate.json"
    final = json.loads(finalpath.read_text())
    assert final["clipped_certificate_passed"] and not final["raw_selfmap_passed"]
    assert Q(final["eta_exact"]) == safe
    assert Q(final["threshold_exact_for_saved_resolvent"]) == threshold
    assert [Q(v) for v in final["L_exact"]] == L
    assert [Q(v) for v in final["M_exact"]] == M
    assert [Q(v) for v in final["normalized_uncertainty_exact"]] == [safe * m for m in M]
    assert final["projection_sha256"] == digest(projection_path)
    for name, expected in final["code_sha256"].items():
        assert digest((OLD if name == "proposal.py" else HERE) / name) == expected
    for key in ("Z", "L", "noise", "quadratic_image", "cubic_image",
                "quartic_image", "tail_image", "selfmap_rows", "derivative_majorant"):
        assert np.array_equal(replay[key], np.asarray(final["outward_interval_recomputation"][key])), key
    return {
        "schema": "optimized-clamped-noise-certificate-independent-audit-v1",
        "passed": True,
        "domain": "theta0+(1/1000)*[-1,1]^18; every original coordinate radius unchanged",
        "nominal_record": "Original exact coupled y0=F(theta0), 200 ideal k/20 samples",
        "source_code_sha256": digest(Path(__file__)),
        "independently_compared_final_certificate_sha256": digest(finalpath),
        "projection_bound_record_sha256": digest(path),
        "projection_sha256": digest(projection_path),
        "design_source_sha256": d["design_source_sha256"],
        "original_certificate_sha256": digest(oldpath),
        "original_input_hashes_replayed": old["input_sha256"],
        "projected_bound_recomputation": "Every saved Z,L,noise,I2,I3,I4,tail,selfmap and K entry matches unchanged full-box compiler exactly",
        "optical_derivatives_recomputed": False,
        "q_exact": str(q),
        "q_decimal_up": decimal(q, 18, True),
        "coordinate_order": d["coordinate_order"],
        "row_noise_L_exact": list(map(str, L)),
        "resolvent_M_exact": list(map(str, M)),
        "resolvent_M_decimal_up": [decimal(v, 12, True) for v in M],
        "eta_max_for_resolvent_test_exact": str(threshold),
        "eta_max_decimal_down": decimal(threshold),
        "eta_max_decimal_up": decimal(threshold, upper=True),
        "limiting_coordinate": d["coordinate_order"][M.index(maximum)],
        "safe_eta_exact": str(safe),
        "safe_eta_decimal": "0.00000098",
        "safe_eta_passes_strictly": True,
        "safe_eta_native_uncertainty_exact": [str(safe * v / 1000) for v in M],
        "safe_eta_native_uncertainty_decimal_up": [decimal(safe * v / 1000, upper=True) for v in M],
        "safe_eta_maximum_native_uncertainty_decimal_up": decimal(safe * maximum / 1000, upper=True),
        "eta_max_endpoint_included_by_continuity": True,
        "original_unclipped_selfmap_test_passes": False,
        "original_unclipped_selfmap_upper": d["selfmap_max"],
        "corrector": "clip(x+C[y0+h-f(x)],-1,1), coordinatewise on original cube",
        "theorem_review": "Clamp is nonexpansive in every diagonal weighted infinity norm. K*w<=q*w, q<1 proves global contraction on B. |x_h|<=eta*(I-K)^-1*L. At eta<eta_max all coordinates are interior, so clamped fixed point is unclipped. Endpoint follows by limit t*h with t<1. Full-data fits are a subset of projected fixed points.",
        "measurement_contract": "||h||inf<=eta around exact nominal y0. For slabs around different y, include its offset ||y-y0||inf before invoking nominal-centered bounds.",
        "pairwise_compatible_bound": "Two same-record epsilon-compatible systems lying in B have coordinate separation at most 2*epsilon*M/1000.",
        "global_exclusion": False,
        "scope": "Improved sufficient certificate, not the actual maximum tolerated by the physical inverse; native length units have no specified hardware calibration.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE / "audit_optimized_tolerance.json"
    if args.verify:
        assert result == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: recomputed full-box projected bounds and exact clamped noise certificate")
    print("eta_max >=", result["eta_max_decimal_down"])
    print("Safe eta", result["safe_eta_decimal"], "maximum native error <=", result["safe_eta_maximum_native_uncertainty_decimal_up"])


if __name__ == "__main__":
    main()
