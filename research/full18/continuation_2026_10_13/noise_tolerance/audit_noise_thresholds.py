"""Independent exact rational audit of the unchanged-box noise thresholds.

This file reads the original saved certificate, not the new threshold compiler.
It verifies final inequalities and the hypotheses for the coordinate-clamped
corrector. Original optical derivative enclosures retain their own arithmetic
contract. No optical evaluation, candidate search, or box reduction is made.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "continuation_2026_10_12" / "curvature_certificate"


def exact(value):
    return Q.from_float(float(value))


def decimal_down(value, digits=24):
    unit = 10**digits
    num = value.numerator * unit // value.denominator
    return f"{num // unit}.{num % unit:0{digits}d}"


def solve(matrix, rhs):
    """Exact Gauss-Jordan, implemented here rather than importing main code."""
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
    path = OLD / "passed_certificate.json"
    d = json.loads(path.read_text())
    assert d["passes"] and d["scale_exact"] == "1/1000"
    assert d["eta_exact"] == "1/100000000"
    assert not d["contraction_weights_change_domain"]
    for name, expected in d["input_sha256"].items():
        assert hashlib.sha256((OLD / name).read_bytes()).hexdigest() == expected, name
    C = np.load(OLD / d["projection_file"])[d["projection_key"]]
    assert C.shape == (18, 400)
    L = [sum(abs(exact(v)) for v in row) for row in C]
    K = [[exact(v) for v in row] for row in d["derivative_majorant"]]
    w = [exact(v) for v in d["weights"]]
    q = exact(d["q_upper"])
    assert all(v > 0 for v in w) and 0 <= q < 1
    assert all(v >= 0 for row in K for v in row)
    for i in range(18):
        assert sum(K[i][j] * w[j] for j in range(18)) <= q * w[i]
        assert Q(1, 100000000) * L[i] <= exact(d["noise"][i])
    terms = ("Z", "quadratic_image", "cubic_image", "quartic_image", "tail_image")
    remainder = [sum(exact(d[name][i]) for name in terms) for i in range(18)]
    direct_rows = [(1 - remainder[i]) / L[i] for i in range(18)]
    direct = min(direct_rows)
    assert direct > 0
    assert all(direct * L[i] + remainder[i] <= 1 for i in range(18))
    direct_limit = direct_rows.index(direct)
    A = [[Q(i == j) - K[i][j] for j in range(18)] for i in range(18)]
    M = solve(A, L)
    assert all(v > 0 for v in M)
    for i in range(18):
        assert M[i] == L[i] + sum(K[i][j] * M[j] for j in range(18))
    threshold = 1 / max(M)
    limit = M.index(max(M))
    assert all(threshold * m <= 1 for m in M)
    assert threshold > direct
    main_path = HERE / "tolerance_certificate.json"
    main = json.loads(main_path.read_text())
    assert Q(main["direct_original_corrector"]["eta_max_exact_for_saved_scalar_bounds"]) == direct
    assert Q(main["clipped_same_box_corrector"]["eta_max_exact_for_saved_resolvent_bound"]) == threshold
    assert [Q(v) for v in main["clipped_same_box_corrector"]["M_exact"]] == M
    assert [Q(v) for v in main["noise_amplification_L_exact"]] == L
    assert [Q(v) for v in main["zero_noise_selfmap_upper_exact"]] == remainder
    assert main["clipped_same_box_corrector"]["safe_simple_eta_passes"]
    assert Q(main["clipped_same_box_corrector"]["safe_simple_eta_exact"]) < threshold
    assert main["source_code_sha256"] == hashlib.sha256((HERE / "tolerance_certificate.py").read_bytes()).hexdigest()
    for row in main["noise_examples"]:
        eta = Q(row["eta_exact"])
        assert row["direct_selfmap_passes"] == (eta <= direct)
        assert row["clipped_corrector_passes"] == (eta <= threshold)
        if eta <= threshold:
            assert [Q(v) for v in row["native_uncertainty_upper_exact"]] == [eta * v / 1000 for v in M]
    return {
        "schema": "independent-unchanged-box-noise-audit-v1",
        "passed": True,
        "original_certificate_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original_input_hashes_checked": d["input_sha256"],
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "independently_compared_certificate_sha256": hashlib.sha256(main_path.read_bytes()).hexdigest(),
        "reviewed_main_script_sha256": main["source_code_sha256"],
        "domain": "theta0 + (1/1000)*[-1,1]^18, unchanged",
        "observation_contract": "||h||inf<=eta relative to exact y0=F(theta0); 400 coordinates",
        "direct_selfmap": {
            "maximum_eta_for_saved_row_bounds_exact": str(direct),
            "decimal_down": decimal_down(direct),
            "limiting_coordinate": d["coordinate_order"][direct_limit],
            "endpoint_included": True,
        },
        "clamped_corrector": {
            "maximum_eta_for_resolvent_interior_test_exact": str(threshold),
            "decimal_down": decimal_down(threshold),
            "limiting_coordinate": d["coordinate_order"][limit],
            "endpoint_included_by_continuity": True,
            "native_uncertainty_formula": "eta*M_i/1000",
            "M_exact": [str(v) for v in M],
            "M_approx": [float(v) for v in M],
            "q_exact": str(q),
        },
        "proof_review": [
            "Coordinatewise clamp onto [-1,1] is nonexpansive in every positive diagonal weighted infinity norm.",
            "Thus T_h=clamp(Phi_h) is a q-contraction and self-map of the entire original cube for every h.",
            "Because clamp(0)=0, |T_h(x)|<=eta*L+K*|x|. Its fixed point obeys |x_h|<=eta*M by the nonnegative Neumann inverse.",
            "For eta<1/max(M), every coordinate is strictly interior. clamp(Phi_h(x_h))=x_h then implies Phi_h(x_h)=x_h.",
            "At eta=1/max(M), take t*h with t<1. The clamped contraction yields continuous fixed points; their unclipped fixed-point identities pass to the limit t=1.",
            "The original Phi remains contractive on the cube, so any full-data solution in the cube equals the corresponding projected fixed point.",
            "Clamped iteration converges from every original-box start. Unclamped iteration is not asserted invariant above its separate direct-self-map threshold.",
        ],
        "different_record_caveat": "For slabs of radius epsilon around y!=y0, require ||y-y0||inf+epsilon within the stated nominal-record allowance. For two compatible systems in B, pairwise native separation is bounded by 2*epsilon*M/1000.",
        "length_units": "Native model units; REPORT.md explicitly does not identify these as millimetres.",
        "scope": "A sufficient local certificate threshold. Not the actual maximal optical noise tolerance, no global uniqueness, no realistic hardware precision established.",
        "new_optical_evaluations": 0,
        "box_changed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    output = HERE / "audit_noise_thresholds.json"
    if args.verify:
        assert result == json.loads(output.read_text())
    else:
        output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: independent exact unchanged-box noise audit")
    print("Direct:", result["direct_selfmap"]["decimal_down"])
    print("Clamp:", result["clamped_corrector"]["decimal_down"])


if __name__ == "__main__":
    main()
