"""Independent finite-output certificate for the six-decimal round trip.

The final estimate and reported observations determine the proof bound; hidden
truth is read only after that bound has been verified. Uses the independently
reviewed unit-ray interval forward circuit and exact rational projections.
No assumption that the nominal record equals this new reported record is made.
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
NOISE = HERE.parent / "noise_tolerance"
OLD = HERE.parents[1] / "continuation_2026_10_12" / "curvature_certificate"
sys.path.insert(0, str(NOISE))
from ambiguity_unit_ray_audit import forward, nominal, iv


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact(value):
    return Q.from_float(float(value))


def endpoint(raw):
    sign, mantissa, exponent, _ = raw
    value = Q(mantissa) * Q(2) ** exponent
    return -value if sign else value


def decimal(value, digits=24, upper=False):
    scale = 10**digits
    n = value.numerator * scale // value.denominator
    if upper and Q(n, scale) < value:
        n += 1
    return f"{n // scale}.{n % scale:0{digits}d}"


def solve(matrix, rhs):
    n = len(rhs)
    aug = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for col in range(n):
        pivot = next(i for i in range(col, n) if aug[i][col])
        aug[pivot], aug[col] = aug[col], aug[pivot]
        scale = aug[col][col]
        aug[col] = [value / scale for value in aug[col]]
        for row in range(n):
            if row != col:
                scale = aug[row][col]
                aug[row] = [a - scale * b for a, b in zip(aug[row], aug[col])]
    assert all(aug[i][j] == int(i == j) for i in range(n) for j in range(n))
    result = [row[-1] for row in aug]
    assert all(sum(matrix[i][j] * result[j] for j in range(n)) == rhs[i] for i in range(n))
    return result


def evaluate():
    scanpath = HERE / "scan_input.json"
    solverpath = HERE / "solver_result.json"
    projectionpath = NOISE / "projection_certificate.json"
    scan = json.loads(scanpath.read_text())
    solver = json.loads(solverpath.read_text())
    proof = json.loads(projectionpath.read_text())
    assert digest(scanpath) == solver["input_sha256"]
    assert digest(HERE / "demo.py") == solver["source_sha256"]
    assert proof["clipped_certificate_passed"]
    for name, expected in proof["original_inputs_replayed"].items():
        assert digest(OLD / name) == expected, name
    for name, expected in proof["code_sha256"].items():
        assert digest((OLD if name == "proposal.py" else NOISE) / name) == expected, name
    cpath = NOISE / proof["projection_file"]
    assert digest(cpath) == solver["projection_sha256"] == proof["projection_sha256"]
    C = [[exact(v) for v in row] for row in np.load(cpath)["C"]]
    assert len(C) == 18 and all(len(row) == 400 for row in C)
    enclosure = proof["outward_interval_recomputation"]
    K = [[exact(v) for v in row] for row in enclosure["derivative_majorant"]]
    w = [exact(v) for v in enclosure["weights"]]
    q = exact(enclosure["q_upper"])
    assert all(v > 0 for v in w) and 0 <= q < 1
    assert all(v >= 0 for row in K for v in row)
    assert all(sum(K[i][j] * w[j] for j in range(18)) <= q * w[i] for i in range(18))
    L = [sum(abs(v) for v in row) for row in C]
    A = [[Q(i == j) - K[i][j] for j in range(18)] for i in range(18)]
    M = solve(A, L)
    assert M == [Q(v) for v in proof["M_exact"]]

    assert len(scan["samples"]) == 200
    assert all(Q(row["time_exact"]) == Q(k, 20) for k, row in enumerate(scan["samples"]))
    y = [Q(row[a]) for row in scan["samples"] for a in ("x", "y")]
    epsilon = Q(scan["observation_error_per_coordinate_exact"])
    assert epsilon == Q(1, 2000000)
    theta = [exact(v) for v in solver["recovered_theta"]]
    assert solver["coordinate_order"] == proof["coordinate_order"]
    iv.dps = 80
    theta_iv = [iv.mpf(v.numerator) / v.denominator for v in theta]
    center = nominal()
    center_bounds = [[endpoint(v) for v in c._mpi_] for c in center]
    normalized_abs = [1000 * max(abs(t - a), abs(t - b))
                      for t, (a, b) in zip(theta, center_bounds)]
    assert all(v < 1 for v in normalized_abs)
    values = [v for sample in range(200) for v in forward(theta_iv, sample)]
    lower = [endpoint(v._mpi_[0]) for v in values]
    upper = [endpoint(v._mpi_[1]) for v in values]
    residual_lo = [observation - hi for observation, hi in zip(y, upper)]
    residual_hi = [observation - lo for observation, lo in zip(y, lower)]
    full_residual = max(max(abs(a), abs(b)) for a, b in zip(residual_lo, residual_hi))
    assert full_residual < epsilon
    projected_lo, projected_hi = [], []
    for row in C:
        projected_lo.append(sum(c * (a if c >= 0 else b) for c, a, b in zip(row, residual_lo, residual_hi)))
        projected_hi.append(sum(c * (b if c >= 0 else a) for c, a, b in zip(row, residual_lo, residual_hi)))
    r = [max(abs(a), abs(b)) for a, b in zip(projected_lo, projected_hi)]
    delta = solve(A, r)
    assert all(v >= 0 for v in delta)
    assert all(delta[i] == r[i] + sum(K[i][j] * delta[j] for j in range(18)) for i in range(18))
    # Existence of clipped fixed point requires no closeness to nominal y0.
    # This strict interior test then identifies it with a raw projected root.
    assert all(normalized_abs[i] + delta[i] < 1 for i in range(18))
    uniform = [(delta[i] + epsilon * M[i]) / 1000 for i in range(18)]
    assert all(v < Q(1, 1000) for v in uniform)
    for i in range(18):
        assert 1000 * uniform[i] == r[i] + epsilon * L[i] + sum(K[i][j] * 1000 * uniform[j] for j in range(18))

    # Hidden truth has not appeared in any preceding proof quantity.
    truthpath = HERE / "truth.json"
    truth = json.loads(truthpath.read_text())
    true_theta = [Q(v) for v in truth["theta_decimal"]]
    assert truth["coordinate_order"] == solver["coordinate_order"]
    true_iv = [iv.mpf(v.numerator) / v.denominator for v in true_theta]
    true_normalized_abs = [1000 * max(abs(t - a), abs(t - b))
                           for t, (a, b) in zip(true_theta, center_bounds)]
    assert all(v < 1 for v in true_normalized_abs)
    true_values = [v for sample in range(200) for v in forward(true_iv, sample)]
    true_residual = max(max(abs(observation - endpoint(value._mpi_[0])),
                            abs(observation - endpoint(value._mpi_[1])))
                        for observation, value in zip(y, true_values))
    assert true_residual <= epsilon
    actual = [abs(a - b) for a, b in zip(theta, true_theta)]
    assert all(a <= u for a, u in zip(actual, uniform))
    assert all(a < Q(1, 1000) for a in actual)
    comparison = json.loads((HERE / "comparison.json").read_text())
    assert [Q(row["absolute_error_exact"]) for row in comparison["rows"]] == actual
    assert comparison["all_18_within_target"]
    paths = [Path(__file__), HERE / "demo.py", scanpath, solverpath, projectionpath,
             cpath, truthpath, HERE / "comparison.json", NOISE / "ambiguity_unit_ray_audit.py"]
    return {
        "schema": "finite-output-local-roundtrip-certificate-v1",
        "passed": True,
        "model": "Coupled three-prism vector Snell; exact 200 ideal times k/20",
        "proof_domain": "Original theta0+(1/1000)*[-1,1]^18; unchanged",
        "reported_record_is_nominal_record": False,
        "reported_record_error_allowance_exact": str(epsilon),
        "unit_ray_interval_precision_decimal_digits": 80,
        "source_sha256": {str(path.relative_to(HERE.parents[1])).replace("\\", "/"): digest(path) for path in paths},
        "original_optical_input_hashes_replayed": proof["original_inputs_replayed"],
        "coordinate_order": solver["coordinate_order"],
        "candidate_native_exact": list(map(str, theta)),
        "candidate_original_box_normalized_abs_upper_exact": list(map(str, normalized_abs)),
        "candidate_all_400_observation_slabs_pass": True,
        "candidate_maximum_residual_decimal_up": decimal(full_residual, upper=True),
        "candidate_maximum_residual_exact": str(full_residual),
        "projected_residual_r_exact": list(map(str, r)),
        "candidate_to_projected_fixed_point_normalized_error_exact": list(map(str, delta)),
        "candidate_to_projected_fixed_point_maximum_native_error_decimal_up": decimal(max(delta) / 1000, upper=True),
        "fixed_point_proved_in_original_box_interior": True,
        "uniform_estimate_error_native_exact": list(map(str, uniform)),
        "uniform_estimate_error_native_decimal_up": [decimal(v, upper=True) for v in uniform],
        "maximum_uniform_native_error_decimal_up": decimal(max(uniform), upper=True),
        "all_native_error_bounds_below_0_001": True,
        "uniform_statement": "For EVERY physical theta in the original box whose 400 coordinates fit this reported scan within epsilon, the finite returned estimate satisfies |theta_hat_i-theta_i|<=uniform_estimate_error_native_exact[i].",
        "proof": "Let Phi_y(x)=x+C[y-f(x)]. Original-box derivative |D Phi_y|<=K is independent of y. For returned xhat and any compatible x in B, |xhat-x|<=K|xhat-x|+r+epsilon*L where r encloses |C(y-f(xhat))|. The positive Neumann inverse gives |xhat-x|<=(I-K)^-1(r+epsilon*L)=delta+epsilon*M. Multiply by 1/1000. Separately, clip(Phi_y) is a contraction for every y; its fixed point lies within delta of xhat, and the verified strict box interior makes it a raw projected fixed point.",
        "truth_role": "Read only after uniform bound was certified; used to check the synthetic benchmark and its rounded measurement contract, not in proof-bound construction or solver input.",
        "truth_original_box_containment_passes": True,
        "truth_measurement_contract_passes": True,
        "truth_maximum_record_error_decimal_up": decimal(true_residual, upper=True),
        "actual_native_error_exact": list(map(str, actual)),
        "actual_maximum_native_error_decimal_up": decimal(max(actual), upper=True),
        "actual_limiting_coordinate": solver["coordinate_order"][actual.index(max(actual))],
        "solver_truth_use_source_review": "demo.py solve() inspected: it reads scan_input.json and frozen C, uses known box/model, and never opens truth.json; separate compare() reads truth only after recovery.",
        "finite_iteration_scope": "Executed binary64 iterations are numerical proposals. The final native point and all bounds above are independently certified; no per-iterate floating-point invariant is assumed.",
        "global_recovery": False,
        "hardware_experiment": False,
        "length_units": "Native model units; no hardware length conversion supplied.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = evaluate()
    path = HERE / "audit_recovery_certificate.json"
    if args.verify:
        assert result == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: finite returned estimate, all 400 observation slabs, all 18 coordinate guarantees")
    for key in ("candidate_maximum_residual_decimal_up", "maximum_uniform_native_error_decimal_up", "actual_maximum_native_error_decimal_up"):
        print(key, result[key])


if __name__ == "__main__":
    main()
