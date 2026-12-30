"""Exact synthetic controls for the outside affine-geometry derivation.

Uses the Python standard library only. No optical module is imported, and no
optical forward model, inverse solver, observation record, or archive is used.
Outputs are never overwritten; select --output for a subsequent retained run.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time


SEED = 20260917
MINIMAX_CASES = 100
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT / "experiments/results/outside_2026_09_17/affine_geometry_control.json"
)
NOTE = ROOT / "paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md"


def poly_add(*polynomials):
    out = {}
    for polynomial in polynomials:
        for monomial, coefficient in polynomial.items():
            out[monomial] = out.get(monomial, 0) + coefficient
    return {key: value for key, value in out.items() if value}


def poly_scale(polynomial, scalar):
    return {key: scalar * value for key, value in polynomial.items() if scalar * value}


def poly_mul(left, right):
    out = {}
    for (a, b), coefficient in left.items():
        for (c, d), other in right.items():
            key = (a + c, b + d)
            out[key] = out.get(key, 0) + coefficient * other
    return {key: value for key, value in out.items() if value}


def polynomial_control():
    """Check the free polynomial identity, with s = x_0 squared."""
    n = {(1, 0): 1}
    s = {(0, 1): 1}
    one = {(0, 0): 1}
    n_minus_s = poly_add(n, poly_scale(s, -1))
    n_minus_one = poly_add(n, poly_scale(one, -1))
    residual = poly_add(
        poly_mul(n_minus_s, n_minus_s),
        poly_scale(
            poly_mul(
                poly_add(one, poly_scale(s, -1)),
                poly_add(poly_mul(n, n), poly_scale(s, -1)),
            ),
            -1,
        ),
        poly_scale(poly_mul(s, poly_mul(n_minus_one, n_minus_one)), -1),
    )
    return {
        "id": "compensated_gain_mixed_derivative_identity",
        "identity": "(n-s)^2 - (1-s)*(n^2-s) - s*(n-1)^2 = 0",
        "variables": ["n", "s=x_0^2"],
        "expanded_residual": [
            {"powers": list(key), "coefficient": str(value)}
            for key, value in sorted(residual.items())
        ],
        "passed": not residual,
    }


def rational_bound_controls():
    b2_squared = Q(81, 25) - Q(4, 29)
    h_lower = Q(37, 100) + Q(3, 10) * Q(44, 25)
    h_upper = Q(3, 8) + Q(3, 10) * Q(177, 100)
    specifications = [
        ("incident_momentum_square_bracket", [Q(37, 100) ** 2, Q(4, 29), Q(3, 8) ** 2]),
        ("second_entry_root_square_bracket", [Q(44, 25) ** 2, b2_squared, Q(177, 100) ** 2]),
        ("second_exit_root_lower_square", [Q(1, 4), Q(109, 100) - h_upper ** 2]),
        ("second_exit_root_upper_square", [Q(109, 100) - h_lower ** 2, Q(27, 50) ** 2]),
        (
            "second_outgoing_momentum_lower",
            [Q(2, 3), (h_lower - Q(3, 10) * Q(27, 50)) / Q(109, 100)],
        ),
        (
            "second_outgoing_momentum_upper",
            [(h_upper - Q(3, 10) * Q(1, 2)) / Q(109, 100), Q(7, 10)],
        ),
        ("third_entry_root_lower_square", [Q(33, 20) ** 2, Q(81, 25) - Q(49, 100)]),
        ("third_exit_crosses_critical_square", [Q(109, 100), Q(697, 600) ** 2]),
        ("beam_tangent_prior_sufficient_bound", [Q(2, 5), Q(25 * 3, 180)]),
    ]
    return [
        {
            "id": name,
            "relation": "strictly increasing chain",
            "exact_values": [str(value) for value in values],
            "passed": all(left < right for left, right in zip(values, values[1:])),
        }
        for name, values in specifications
    ]


def minimax_control(case, random):
    count = 1 + case % 6
    coefficients = [Q(random.randint(1, 11), random.randint(1, 13)) for _ in range(count)]
    if case % 10 == 0:
        coefficients[0] = Q(1, 10 ** 12)
    observations = [Q(random.randint(-50, 50), random.randint(1, 7)) for _ in range(count)]
    lower, upper = Q(-3), Q(5)

    # Independent exact direct minimum: a convex piecewise-affine scalar
    # function attains a minimum at a domain endpoint or a line intersection.
    lines = [
        (sign * h, -sign * w)
        for h, w in zip(coefficients, observations)
        for sign in (-1, 1)
    ]
    candidates = {lower, upper}
    for j, (slope, constant) in enumerate(lines):
        for other_slope, other_constant in lines[:j]:
            if slope != other_slope:
                point = (other_constant - constant) / (slope - other_slope)
                if lower <= point <= upper:
                    candidates.add(point)
    direct = min(max(slope * point + constant for slope, constant in lines) for point in candidates)

    # Formula (8), evaluated exactly and independently of line enumeration.
    pairwise = [
        abs(coefficients[j] * observations[i] - coefficients[i] * observations[j])
        / (coefficients[i] + coefficients[j])
        for i in range(count)
        for j in range(count)
    ]
    projected = max(
        [Q(0)]
        + pairwise
        + [h * lower - w for h, w in zip(coefficients, observations)]
        + [w - h * upper for h, w in zip(coefficients, observations)]
    )
    return {
        "id": f"source_minimax_{case:03d}",
        "case": case,
        "positive_source_coefficients": [str(value) for value in coefficients],
        "scalar_targets": [str(value) for value in observations],
        "source_prior": [str(lower), str(upper)],
        "enumerated_candidate_count": len(candidates),
        "direct_exact_minimum": str(direct),
        "projected_exact_minimum": str(projected),
        "passed": direct == projected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite retained evidence: {output}")

    start = time.perf_counter()
    results = []
    failures = []
    try:
        results.append(polynomial_control())
    except Exception as error:
        failures.append({"id": "polynomial_control", "exception_type": type(error).__name__, "message": str(error)})
    try:
        results.extend(rational_bound_controls())
    except Exception as error:
        failures.append({"id": "rational_bound_controls", "exception_type": type(error).__name__, "message": str(error)})
    random = Random(SEED)
    for case in range(MINIMAX_CASES):
        try:
            results.append(minimax_control(case, random))
        except Exception as error:
            failures.append({"id": f"source_minimax_{case:03d}", "exception_type": type(error).__name__, "message": str(error)})
    failures.extend({"id": result["id"], "reason": "exact comparison failed"} for result in results if not result["passed"])

    source_files = [Path(__file__).resolve(), NOTE]
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Exact symbolic and synthetic algebra only; no optical imports, evaluations, decisions, observations, or archives.",
        "python": sys.version,
        "random_seed": SEED,
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "expected_counts": {"polynomial_identities": 1, "rational_bound_controls": 9, "synthetic_minimax_controls": 100, "total": 110},
        "completed_counts": {
            "polynomial_identities": sum(result["id"] == "compensated_gain_mixed_derivative_identity" for result in results),
            "rational_bound_controls": sum("relation" in result for result in results),
            "synthetic_minimax_controls": sum(result["id"].startswith("source_minimax_") for result in results),
            "total": len(results),
            "passed": sum(result["passed"] for result in results),
            "failures": len(failures),
        },
        "historical_failed_attempts": [{
            "status": "preserved, not re-executed",
            "context": "Initial interactive control command before this standard-library script existed.",
            "exception_type": "ModuleNotFoundError",
            "message": "No module named 'sympy'",
            "assertions_executed": 0,
            "resolution": "Use exact polynomial dictionaries and fractions from the Python standard library.",
        }],
        "elapsed_seconds": time.perf_counter() - start,
        "results": results,
        "failures": failures,
        "passed": not failures and len(results) == 110,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a concurrent run using this path.
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"output": str(output), "passed": report["passed"], "counts": report["completed_counts"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
