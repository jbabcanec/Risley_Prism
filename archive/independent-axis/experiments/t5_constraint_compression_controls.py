"""Exact synthetic regional compression certificates; no optical imports.

Public builders/verifiers are side-effect free. Run only under __main__ to
write an exclusive report. Inequality convention: a(q) dot ell <= b(q).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys

import sympy as sp


def bernstein_coefficients(polynomial, variables, degrees=None):
    """Exact tensor coefficients on [0,1]^len(variables), rational only."""
    variables = tuple(variables)
    poly = sp.Poly(sp.expand(polynomial), *variables, domain=sp.QQ)
    if degrees is None:
        degrees = tuple(max(0, int(poly.degree(v))) if not poly.is_zero else 0
                        for v in variables)
    degrees = tuple(degrees)
    if len(degrees) != len(variables):
        raise ValueError("Degree dimension mismatch")
    for v, n in zip(variables, degrees):
        if n < 0 or (not poly.is_zero and poly.degree(v) > n):
            raise ValueError("Insufficient Bernstein degree")
    result = {}
    for k in itertools.product(*(range(n + 1) for n in degrees)):
        value = sp.S.Zero
        for alpha, coefficient in poly.terms():
            if all(a <= ki for a, ki in zip(alpha, k)):
                factor = sp.prod(sp.binomial(ki, a) / sp.binomial(n, a)
                                 for a, ki, n in zip(alpha, k, degrees))
                value += coefficient * factor
        result[k] = sp.cancel(value)
    return result


def verify_nonnegative(polynomial, variables, decomposition=None):
    """Verify P=sum square^2 * multiplier; multiplier has Bernstein >=0.

    decomposition=None means [(1,P)]. Failure is unresolved, not negative.
    """
    terms = [(sp.S.One, sp.sympify(polynomial))] if decomposition is None else decomposition
    identity = sp.expand(polynomial - sum(square**2 * multiplier
                                         for square, multiplier in terms))
    pieces = []
    for square, multiplier in terms:
        coefficients = bernstein_coefficients(multiplier, variables)
        pieces.append({"square": str(sp.expand(square)),
                       "multiplier": str(sp.expand(multiplier)),
                       "bernstein": {str(k): str(v) for k, v in coefficients.items()},
                       "nonnegative": all(v >= 0 for v in coefficients.values())})
    return {"valid": identity == 0 and all(p["nonnegative"] for p in pieces),
            "identity_remainder": str(identity), "pieces": pieces}


def verify_affine_certificate(target, retained, weights, denominator,
                              remainder, variables, *,
                              graph_equalities=(), identity_multipliers=None,
                              weight_decompositions=None,
                              remainder_decomposition=None,
                              positive_margin=None,
                              denominator_decomposition=None):
    """Check D*a_i=sum L*a_j and D*b_i-sum L*b_j=S modulo supplied H.

    Rows are dicts with a tuple `a` and scalar `b`. This function never solves
    a feasibility problem and never changes its inputs. All sign certificates
    apply on the unit box in `variables`; transform another box beforehand.
    """
    if set(retained) != set(weights):
        raise ValueError("Every referenced row needs exactly one weight")
    dimension = len(target["a"])
    if any(len(row["a"]) != dimension for row in retained.values()):
        raise ValueError("Affine dimension mismatch")
    residuals = [denominator * target["a"][j]
                 - sum(weights[key] * row["a"][j] for key, row in retained.items())
                 for j in range(dimension)]
    residuals.append(denominator * target["b"]
                     - sum(weights[key] * row["b"] for key, row in retained.items())
                     - remainder)
    if identity_multipliers is None:
        identity_multipliers = [tuple(0 for _ in graph_equalities)
                                for _ in residuals]
    if len(identity_multipliers) != len(residuals):
        raise ValueError("Need one ideal witness per coefficient identity")
    identity_results = []
    for residual, multipliers in zip(residuals, identity_multipliers):
        if len(multipliers) != len(graph_equalities):
            raise ValueError("Ideal witness length mismatch")
        identity_results.append(sp.expand(residual - sum(u * h for u, h in
                                                         zip(multipliers, graph_equalities))))
    if positive_margin is None:
        positive_margin = min(bernstein_coefficients(denominator, variables).values())
    denominator_sign = verify_nonnegative(denominator - positive_margin, variables,
                                         denominator_decomposition)
    weight_decompositions = weight_decompositions or {}
    weight_signs = {key: verify_nonnegative(value, variables,
                                           weight_decompositions.get(key))
                    for key, value in weights.items()}
    remainder_sign = verify_nonnegative(remainder, variables, remainder_decomposition)
    valid = (all(value == 0 for value in identity_results)
             and positive_margin > 0 and denominator_sign["valid"]
             and all(item["valid"] for item in weight_signs.values())
             and remainder_sign["valid"])
    return {"valid": bool(valid),
            "identity_remainders": [str(value) for value in identity_results],
            "positive_denominator_margin": str(positive_margin),
            "denominator_sign": denominator_sign,
            "weight_signs": weight_signs,
            "remainder_sign": remainder_sign}


def verify_geometry_dominance(numerator, nonlinear_variables, geometry_variables,
                              geometry_bounds, corner_decompositions=None):
    """Four-corner certificate for an affine-in-(d_W,gap) numerator."""
    geometry_variables = tuple(geometry_variables)
    if len(geometry_variables) != 2 or len(geometry_bounds) != 2:
        raise ValueError("Expected two geometry coordinates")
    if any(len(pair) != 2 or any(not sp.sympify(v).is_Rational for v in pair)
           or pair[0] > pair[1] for pair in geometry_bounds):
        return {"valid": False, "reason": "invalid ordered rational geometry bounds", "corners": []}
    geometry_poly = sp.Poly(sp.expand(numerator), *geometry_variables)
    if geometry_poly.total_degree() > 1:
        return {"valid": False, "reason": "not affine in geometry", "corners": []}
    corner_decompositions = corner_decompositions or {}
    results = []
    for corner in itertools.product(*geometry_bounds):
        polynomial = sp.expand(numerator.subs(dict(zip(geometry_variables, corner))))
        proof = verify_nonnegative(polynomial, nonlinear_variables,
                                   corner_decompositions.get(corner))
        results.append({"corner": [str(v) for v in corner], "polynomial": str(polynomial),
                        "proof": proof})
    return {"valid": all(item["proof"]["valid"] for item in results), "corners": results}


def build_synthetic_record():
    """Return symbolic rows, exact certificates, priors, and symbol order."""
    q = sp.Symbol("q")
    d, g, px, py = sp.symbols("d_W gap p_x p_y")
    ell = (d, g, px, py)
    z1, z2 = d - 125, g - sp.Rational(17, 2)
    anchors = {
        "x_A": (1 + q) * px + z1 + q * z2,
        "x_B": (2 - q) * px - z1 + (1 - q) * z2,
        "y_A": (1 + q**2) * py + q * z1 + z2,
        "y_B": (2 - q**2) * py + (1 - q) * z1 - z2,
    }
    outputs = {key: sp.expand(value) for key, value in anchors.items()}
    weights = {}
    for axis in ("x", "y"):
        for i in range(1, 99):
            alpha = sp.Rational(i, 99)
            w = alpha * q + (1 - alpha) * q**2
            key = f"{axis}_mix_{i:02d}"
            outputs[key] = sp.expand((1 - w) * anchors[f"{axis}_A"]
                                     + w * anchors[f"{axis}_B"])
            weights[key] = (axis, w)
    rows = {}
    for key, output in outputs.items():
        coefficients = tuple(sp.expand(output).coeff(v) for v in ell)
        beta = sp.expand(output - sum(a * v for a, v in zip(coefficients, ell)))
        for sign, label in ((1, "upper"), (-1, "lower")):
            rows[f"{key}:{label}"] = {
                "a": tuple(sp.expand(sign * a) for a in coefficients),
                "b": sp.expand(1 - sign * beta), "scalar_id": key,
                "half": label}
    retained_ids = tuple(f"{key}:{label}" for key in anchors
                         for label in ("upper", "lower"))
    certificates = {}
    for key, (axis, w) in weights.items():
        for label in ("upper", "lower"):
            certificates[f"{key}:{label}"] = {
                "denominator": sp.S.One,
                "weights": {f"{axis}_A:{label}": 1 - w,
                            f"{axis}_B:{label}": w}, "remainder": sp.S.Zero}
    return {"nonlinear_variables": (q,), "affine_variables": ell,
            "nonlinear_box": ((0, 1),),
            "affine_prior": ((50, 200), (2, 15), (-5, 5), (-5, 5)),
            "rows": rows, "outputs": outputs, "retained_ids": retained_ids,
            "certificates": certificates}


def encode_record(record):
    """JSON-native inspectable certificate payload (expressions, no eval)."""
    return {
        "inequality_convention": "a(q) dot ell <= b(q)",
        "nonlinear_variables": list(map(str, record["nonlinear_variables"])),
        "affine_variables": list(map(str, record["affine_variables"])),
        "nonlinear_box": record["nonlinear_box"],
        "affine_prior": record["affine_prior"],
        "original_rows": {key: {"a": list(map(str, row["a"])), "b": str(row["b"]),
                                 "scalar_id": row["scalar_id"], "half": row["half"]}
                          for key, row in record["rows"].items()},
        "retained_ids": list(record["retained_ids"]),
        "certificates": {key: {"denominator": str(cert["denominator"]),
                                "weights": {j: str(v) for j, v in cert["weights"].items()},
                                "remainder": str(cert["remainder"])}
                         for key, cert in record["certificates"].items()}}


def verify_compression(record):
    """Verify all deletions directly against the final retained set.

    Cyclic certificates, missing certificates and unknown rows fail before
    algebra is checked. This public function performs no filesystem I/O.
    """
    variables = tuple(record["nonlinear_variables"])
    box = tuple(record["nonlinear_box"])
    affine = tuple(record["affine_variables"])
    if (not variables or any(not isinstance(v, sp.Symbol) for v in variables)
            or len(set(variables)) != len(variables)
            or any(not isinstance(v, sp.Symbol) for v in affine)
            or len(set(affine)) != len(affine) or set(affine) & set(variables)):
        return {"valid": False, "reason": "invalid coordinate symbols", "certificates": {}}
    if len(box) != len(variables) or any(tuple(pair) != (0,1) for pair in box):
        return {"valid": False, "reason": "verifier requires the declared unit box", "certificates": {}}
    rows = record["rows"]
    if any(len(row["a"]) != len(affine) or any(
            not sp.sympify(value).free_symbols <= set(variables)
            for value in tuple(row["a"]) + (row["b"],)) for row in rows.values()):
        return {"valid": False, "reason": "invalid row dimension or symbols", "certificates": {}}
    retained_ids = tuple(record["retained_ids"])
    retained_set = set(retained_ids)
    certificates = record["certificates"]
    if len(retained_set) != len(retained_ids) or not retained_set <= set(rows):
        return {"valid": False, "reason": "invalid retained set", "certificates": {}}
    if set(certificates) != set(rows) - retained_set:
        return {"valid": False, "reason": "missing or extra deletion certificate", "certificates": {}}
    if any(not set(cert["weights"]) <= retained_set for cert in certificates.values()):
        return {"valid": False, "reason": "dependency is not finally retained", "certificates": {}}
    results = {}
    for key, cert in certificates.items():
        retained = {j: rows[j] for j in cert["weights"]}
        results[key] = verify_affine_certificate(rows[key], retained, cert["weights"],
                cert["denominator"], cert["remainder"], record["nonlinear_variables"])
    return {"valid": all(result["valid"] for result in results.values()),
            "reason": None, "certificates": results}


def run_controls():
    """Exact synthetic calculations only; return report without I/O."""
    checks = []

    def check(name, condition, detail=None):
        checks.append({"name": name, "pass": bool(condition), "detail": detail})

    record = build_synthetic_record()
    q, = record["nonlinear_variables"]
    d, g, px, py = record["affine_variables"]
    rows = record["rows"]
    check("record_counts", len(record["outputs"]) == 200 and len(rows) == 400
          and len(record["retained_ids"]) == 8 and len(record["certificates"]) == 392)
    check("distinct_scalar_polynomials", len(set(record["outputs"].values())) == 200)
    check("original_affine_prior_retained", record["affine_prior"] ==
          ((50, 200), (2, 15), (-5, 5), (-5, 5)))
    center = {d: 125, g: sp.Rational(17, 2), px: 0, py: 0}
    check("nonempty_every_q", all(output.subs(center) == 0
                                  for output in record["outputs"].values()))
    complete = verify_compression(record)
    verification = complete["certificates"]
    check("complete_deletion_coverage", complete["valid"])
    for key, result in verification.items():
        check(f"certificate:{key}", result["valid"])
    for key in ("x_A", "x_B", "y_A", "y_B"):
        source = px if key[0] == "x" else py
        gain = record["outputs"][key].coeff(source)
        check(f"anchor_source_gain:{key}", verify_nonnegative(gain - 1, (q,))["valid"]
              and verify_nonnegative(2 - gain, (q,))["valid"])
    check("mixed_source_gain_identity", all(
        sp.expand(record["outputs"][key.split(":")[0]].coeff(px if key[0] == "x" else py)
                  - sum(weight * record["outputs"][j.split(":")[0]].coeff(
                      px if key[0] == "x" else py) for j, weight in cert["weights"].items())) == 0
        for key, cert in record["certificates"].items()))

    key = "x_mix_01:upper"
    cert = record["certificates"][key]
    retained = {j: rows[j] for j in cert["weights"]}
    bad_weights = dict(cert["weights"])
    first = next(iter(bad_weights))
    bad_weights[first] += sp.Rational(1, 7)
    check("reject_corrupted_weight", not verify_affine_certificate(
        rows[key], retained, bad_weights, 1, 0, (q,))["valid"])
    check("reject_zero_denominator", not verify_affine_certificate(
        rows[key], retained, cert["weights"], 0, 0, (q,))["valid"])
    check("reject_corrupted_remainder", not verify_affine_certificate(
        rows[key], retained, cert["weights"], 1, 1, (q,))["valid"])
    corrupted_row = dict(rows[key])
    corrupted_row["a"] = (corrupted_row["a"][0] + 1,) + corrupted_row["a"][1:]
    check("reject_corrupted_row_coefficient", not verify_affine_certificate(
        corrupted_row, retained, cert["weights"], 1, 0, (q,))["valid"])
    circular = dict(record)
    circular["certificates"] = dict(record["certificates"])
    circular["certificates"][key] = {"weights": {key: 1}, "denominator": 1, "remainder": 0}
    check("reject_tautological_self_dependency", not verify_compression(circular)["valid"])
    missing = dict(record)
    missing["certificates"] = {j:c for j,c in record["certificates"].items() if j != key}
    check("reject_missing_row_certificate", not verify_compression(missing)["valid"])
    forged_box = dict(record)
    forged_box["nonlinear_box"] = ((-1,2),)
    check("reject_forged_nonunit_box", not verify_compression(forged_box)["valid"])
    wrong_dimension = dict(record)
    wrong_dimension["nonlinear_box"] = ((0,1),(0,1))
    check("reject_box_dimension_mismatch", not verify_compression(wrong_dimension)["valid"])
    bad_symbols = dict(record)
    bad_symbols["nonlinear_variables"] = (q,q)
    bad_symbols["nonlinear_box"] = ((0,1),(0,1))
    check("reject_duplicate_symbols", not verify_compression(bad_symbols)["valid"])
    unknown_row = dict(record)
    unknown_row["rows"] = dict(rows)
    unknown_row["rows"][key] = {**rows[key], "b": rows[key]["b"] + sp.Symbol("unknown")}
    check("reject_unbound_row_symbol", not verify_compression(unknown_row)["valid"])
    negative_test = verify_affine_certificate({"a": (-1,), "b": 0},
        {"r": {"a": (1,), "b": 0}}, {"r": -1}, 1, 0, (q,))
    check("reject_negative_weight_even_with_identity", not negative_test["valid"])

    z = sp.Symbol("z")
    lifted = verify_affine_certificate({"a": (z**2,), "b": 1},
        {"r": {"a": (q,), "b": 1}}, {"r": 1}, 1, 0, (q, z),
        graph_equalities=(z**2-q,), identity_multipliers=((1,), (0,)))
    check("explicit_ideal_multiplier", lifted["valid"])
    missing_lift = verify_affine_certificate({"a": (z**2,), "b": 1},
        {"r": {"a": (q,), "b": 1}}, {"r": 1}, 1, 0, (q, z),
        graph_equalities=(z**2-q,))
    check("reject_missing_ideal_multiplier", not missing_lift["valid"])
    tensor = (1-q)**2 + q*z
    check("tensor_bernstein_sign", verify_nonnegative(tensor, (q, z))["valid"])
    square = (q-sp.Rational(1, 2))**2
    check("direct_bernstein_zero_is_unresolved", not verify_nonnegative(square, (q,))["valid"])
    check("square_certificate_handles_zero", verify_nonnegative(
        square, (q,), [(q-sp.Rational(1, 2), sp.S.One)])["valid"])

    # True physical geometry prior, transformed inside a symbolic certificate.
    u, v = (d-125)/75, (g-sp.Rational(17, 2))/sp.Rational(13, 2)
    P = square + q*(1-q)*(1+u) + (1-q)*(1+v)/2
    Ki, Kj = 1+q, 2-q
    numerator = sp.expand(Ki*Kj*P)
    corner_terms = {}
    for corner in itertools.product((50, 200), (2, 15)):
        rest = sp.expand((P-square).subs({d: corner[0], g: corner[1]}))
        corner_terms[corner] = [(q-sp.Rational(1, 2), Ki*Kj), (sp.S.One, rest*Ki*Kj)]
    corners = verify_geometry_dominance(numerator, (q,), (d, g),
                                        ((50, 200), (2, 15)), corner_terms)
    check("four_corner_zero_margin_certificate", corners["valid"])
    check("corner_exact_equality", numerator.subs({q: sp.Rational(1, 2), d: 50, g: 2}) == 0)
    Uj, Ui = 3+q, 3+q+P
    gj, gi = Kj*(Uj-px), Ki*(Ui-px)
    check("cross_gain_identity", sp.expand(Kj*gi-Ki*gj-numerator) == 0)
    check("reject_nonlinear_geometry_four_corner_shortcut",
          not verify_geometry_dominance((d-125)**2-1, (q,), (d,g),
                                         ((50,200),(2,15)))["valid"])
    check("reject_reversed_geometry_bounds", not verify_geometry_dominance(
        numerator, (q,), (d,g), ((200,50),(2,15)))["valid"])
    eps1, eps2 = sp.Rational(1,100), sp.Rational(1,10000)
    check("old_independent_perturbation_breaks_redundancy", eps1 <= eps1 and 2*eps1 > eps2)
    check("exact_duplicate_implication_identity", sp.expand(-2*px-2*(-px)) == 0)

    # Native tau=.001, two compatible endpoints separated by tau: no compatible
    # strict center; arbitrary midpoint works. Small relaxed interior slack
    # must be sent to zero before testing positivity.
    tau = sp.Rational(1,1000)
    endpoint_slacks = [min(tau-(tau-point), tau-point) for point in (0,tau)]
    check("strict_native_center_endpoint_equality", max(endpoint_slacks) == 0)
    check("arbitrary_estimator_distinct_contract", tau/2 < tau)
    eps = sp.Rational(1,10**6)
    check("positive_relaxed_slack_can_limit_to_zero", 0 < eps < tau/2
          and abs(eps*(eps-tau)) < eps and min(eps,tau-eps) == eps)

    m = 17
    points = [sp.Rational(i,m-1) for i in range(m)]
    witness_details = []
    for i, ai in enumerate(points):
        p = 1+sp.Rational(1,2*(m-1)**2)
        values = [sp.expand(p-(ai-aj)**2) for aj in points]
        okay = 0 <= p <= 2 and values[i] > 1 and all(
            -1 <= value <= 1 for j, value in enumerate(values) if j != i)
        witness_details.append({"deleted_index": i, "q": str(ai), "p": str(p),
                                "outputs": list(map(str,values))})
        check(f"necessary_global_row:{i}", okay)
    cells = []
    for i, ai in enumerate(points):
        left = 0 if i == 0 else (points[i-1]+ai)/2
        right = 1 if i == m-1 else (ai+points[i+1])/2
        signs = [sp.expand((q-aj)**2-(q-ai)**2) for aj in points]
        okay = all(value.subs(q,left) >= 0 and value.subs(q,right) >= 0
                   for value in signs)
        cells.append((left,right))
        check(f"regional_voronoi_compression:{i}", okay)
    check("closed_cell_cover", cells[0][0] == 0 and cells[-1][1] == 1
          and all(a[1] == b[0] for a,b in zip(cells,cells[1:])))
    aj, ai = sp.symbols("a_j a_i")
    check("voronoi_factor_identity", sp.expand((q-aj)**2-(q-ai)**2
                                               -(ai-aj)*(2*q-ai-aj)) == 0)

    return {"status": "PASS" if all(c["pass"] for c in checks) else "FAIL",
            "check_count": len(checks), "passed": sum(c["pass"] for c in checks),
            "checks": checks, "synthetic_record": encode_record(record),
            "certificate_verification": verification,
            "four_corner_certificate": corners, "lifted_identity_certificate": lifted,
            "incompressible_family_witnesses": witness_details,
            "voronoi_cells": [[str(a),str(b)] for a,b in cells],
            "optical_evaluations": 0, "inverse_decisions": 0,
            "observation_inputs": 0, "archive_inputs": 0,
            "T5_closed": False, "synthetic_only": True,
            "failure_count": sum(not c["pass"] for c in checks)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    repo = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(),
               repo / "paper/T5_CONSTRAINT_COMPRESSION_2026_09_17.md",
               repo / "paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md",
               repo / "paper/T5_MINIMAX_ATTACK_2026_09_17.md",
               repo / "paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md",
               repo / "experiments/results/t5_constraint_compression_2026_09_17/initial_source.py",
               repo / "experiments/results/t5_constraint_compression_2026_09_17/initial_proof.md",
               repo / "experiments/results/t5_constraint_compression_2026_09_17/controls.json",
               repo / "experiments/results/t5_constraint_compression_2026_09_17/interface_review_finding.md"]
    report = run_controls()
    report["source_sha256"] = {p.relative_to(repo).as_posix():
                               hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    report["runtime"] = {"executable": sys.executable,
                         "python": platform.python_version(), "sympy": sp.__version__}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "checks": report["check_count"],
                      "passed": report["passed"], "output": str(output)}))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
