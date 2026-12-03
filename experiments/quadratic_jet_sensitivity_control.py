"""Exact certificates for bounded-error linear quadratic-jet inversion.

Linear-programming calls propose sparse left inverses and dual vectors.
All reported lower/upper bounds are then checked with exact rationals.
No optical forward calls, archive reads, or finite-error inverse claims.
"""
from __future__ import annotations

import os

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import linprog


def rational_string(value):
    return str(sp.cancel(value))


def certify_row(jacobian, scale, weights, row):
    """Bound min sum_j weights_j |w_j| subject to w J=e_row.

    Solve in scaled physical coordinates for proposal conditioning, then
    express primal/dual certificates in the original twelve coordinates.
    """
    scaled = jacobian * sp.diag(*scale)
    numeric = np.array(scaled, dtype=float)
    costs = np.array(weights, dtype=float)
    rhs = np.zeros(jacobian.cols)
    rhs[row] = 1.0
    proposal = linprog(
        np.r_[costs, costs],
        A_eq=np.c_[numeric.T, -numeric.T],
        b_eq=rhs,
        bounds=(0, None),
        method="highs",
    )
    if not proposal.success:
        raise RuntimeError(proposal.message)
    numerical_primal = proposal.x[:jacobian.rows] - proposal.x[jacobian.rows:]
    support = [i for i, value in enumerate(numerical_primal) if abs(value) > 1e-8]
    basis = scaled.T.extract(range(jacobian.cols), support)
    target = sp.eye(jacobian.cols)[:, row]
    sparse, free = basis.gauss_jordan_solve(target)
    assert free.rows == 0, "The proposed sparse primal must be uniquely reconstructible."
    primal_scaled = sp.zeros(jacobian.rows, 1)
    for index, value in zip(support, sparse):
        primal_scaled[index] = value
    assert scaled.T * primal_scaled == target
    primal = scale[row] * primal_scaled
    assert jacobian.T * primal == target
    upper = sum(weights[j] * abs(primal[j]) for j in range(jacobian.rows))

    # Any rational approximation is allowed: explicitly scale it to exact
    # feasibility. Thus no floating-point LP status enters the certificate.
    dual_scaled = sp.Matrix([
        sp.Rational(Fraction(float(value)).limit_denominator(10**9))
        for value in proposal.eqlin.marginals
    ])
    predicted = scaled * dual_scaled
    correction = max([sp.S.One] + [abs(predicted[j]) / weights[j] for j in range(jacobian.rows)])
    dual = sp.diag(*scale) * dual_scaled / correction
    exact_image = jacobian * dual
    assert all(abs(exact_image[j]) <= weights[j] for j in range(jacobian.rows))
    lower = dual[row]
    assert 0 < lower <= upper
    assert upper - lower <= sp.Rational(1, 10**6) * upper
    return {
        "lower_exact": rational_string(lower),
        "upper_exact": rational_string(upper),
        "lower": float(lower),
        "upper": float(upper),
        "relative_bracket_gap": float((upper - lower) / upper),
        "primal_left_inverse_row_exact": [rational_string(v) for v in primal],
        "dual_parameter_direction_exact": [rational_string(v) for v in dual],
        "support_zero_based": support,
    }


def highest_degree_lower_directions(jacobian, scale, degree, top_degree=2, top_cap=4):
    """Exact feasible duals giving lower bounds proportional to epsilon^-degree."""
    low_rows = [i for i, value in enumerate(degree) if value < top_degree]
    quad_rows = [i for i, value in enumerate(degree) if value == top_degree]
    low = jacobian.extract(low_rows, range(jacobian.cols))
    quad = jacobian.extract(quad_rows, range(jacobian.cols))
    null_basis = sp.Matrix.hstack(*low.nullspace())
    assert null_basis.cols > 0 and low * null_basis == sp.zeros(low.rows, null_basis.cols)
    _, selected = null_basis.T.rref()
    selected = list(selected)
    left = null_basis.extract(selected, range(null_basis.cols)).inv()
    scaled_low = np.array(low * sp.diag(*scale), dtype=float)
    scaled_quad = np.array(quad * sp.diag(*scale), dtype=float)
    result = []
    for i in range(jacobian.cols):
        cost = np.zeros(jacobian.cols)
        cost[i] = -1
        proposal = linprog(
            cost,
            A_ub=np.r_[scaled_quad, -scaled_quad],
            b_ub=np.full(2 * quad.rows, float(top_cap)),
            A_eq=scaled_low,
            b_eq=np.zeros(low.rows),
            bounds=[(None, None)] * jacobian.cols,
            method="highs",
        )
        assert proposal.success, proposal.message
        proposed_native = [
            scale[j] * sp.Rational(Fraction(float(proposal.x[j])).limit_denominator(10**9))
            for j in range(jacobian.cols)
        ]
        coordinates = left * sp.Matrix([proposed_native[j] for j in selected])
        direction = null_basis * coordinates
        image = quad * direction
        correction = max([sp.S.One] + [abs(v) / top_cap for v in image])
        direction /= correction
        assert low * direction == sp.zeros(low.rows, 1)
        assert all(abs(v) <= top_cap for v in quad * direction)
        assert direction[i] >= 0
        result.append({
            "highest_degree_lower_coefficient_exact": rational_string(direction[i]),
            "highest_degree_lower_coefficient": float(direction[i]),
            "inverse_epsilon_power": top_degree,
            "dual_direction_exact": [rational_string(v) for v in direction],
        })
    return result


def main():
    directory = Path(__file__).resolve().parent / "results" / "quadratic_physical_2026_09_22"
    rank_input = json.loads((directory / "rank.json").read_text(encoding="utf-8"))
    jacobian = sp.Matrix([
        [sp.Rational(v) for v in row]
        for row in rank_input["jacobian_exact_rational"]
    ])
    names = list(rank_input["parameters"])
    assert jacobian.shape == (20, 12)
    # These scales condition the LP proposals only. Exact certificates and
    # reported constants are expressed in unscaled parameter coordinates.
    scale = [sp.Rational(1, 10), sp.Rational(1, 8), sp.Rational(1, 12)] + [sp.Rational(1, 2)] * 3
    scale += [sp.Integer(100), sp.Integer(10), sp.Integer(10), sp.Integer(10), sp.Rational(1, 10), sp.Rational(1, 10)]
    degree = [0, 1, 1, 1, 2, 2, 2, 2, 2, 2] * 2
    native_projection_caps = [7, 16, 16, 16, 4, 4, 4, 4, 4, 4] * 2
    selected = rank_input["selected_output_rows_zero_based"]
    selected_inverse = jacobian.extract(selected, range(12)).inv()
    asymptotic_lower = highest_degree_lower_directions(jacobian, scale, degree)
    cases = []
    for epsilon in (sp.S.One, sp.Rational(1, 2), sp.Rational(1, 4)):
        weights = [sp.Rational(cap) / epsilon**deg for cap, deg in zip(native_projection_caps, degree)]
        bounds = []
        for i, name in enumerate(names):
            certificate = certify_row(jacobian, scale, weights, i)
            certificate["parameter"] = name if i >= 3 else f"alpha{i+1}"
            certificate["quadratic_only_lower_direction"] = asymptotic_lower[i]
            selected_bound = sum(abs(selected_inverse[i, j]) * weights[k] for j, k in enumerate(selected))
            certificate["selected_12_row_upper_exact"] = rational_string(selected_bound)
            certificate["selected_12_row_upper"] = float(selected_bound)
            # A=epsilon alpha, so this final conversion changes only the
            # three amplitude coordinates; sigma remains a direction sine.
            physical_factor = epsilon if i < 3 else sp.S.One
            certificate["physical_coordinate_upper"] = float(physical_factor * sp.Rational(certificate["upper_exact"]))
            bounds.append(certificate)
        cases.append({
            "epsilon_exact": str(epsilon),
            "normalized_coefficient_caps_exact": [str(v) for v in weights],
            "bounds": bounds,
        })
        print(json.dumps({
            "epsilon": str(epsilon),
            "parameter_upper_bounds": {item["parameter"]: item["upper"] for item in bounds},
            "max_relative_bracket_gap": max(item["relative_bracket_gap"] for item in bounds),
        }))
    # A fixed exact left inverse is a valid chart for every epsilon. Its
    # bounded-error amplification is C0+C1/epsilon+C2/epsilon^2.
    fixed_chart = []
    for i, item in enumerate(cases[0]["bounds"]):
        primal = [sp.Rational(v) for v in item["primal_left_inverse_row_exact"]]
        coefficients = [
            sum(abs(primal[j]) * native_projection_caps[j] for j in range(20) if degree[j] == power)
            for power in range(3)
        ]
        fixed_chart.append({
            "parameter": item["parameter"],
            "gain_polynomial_in_inverse_epsilon_exact": [str(v) for v in coefficients],
            "gain_polynomial_in_inverse_epsilon": [float(v) for v in coefficients],
        })
    payload = {
        "scope": "Exact bounded-error minimax linear sensitivity of the physical quadratic-jet tangent map; not a finite nonlinear or full-record noise certificate.",
        "input": "rank.json",
        "parameter_order": [f"alpha{i+1}" if i < 3 else name for i, name in enumerate(names)],
        "coefficient_order": ["p", "l1", "l2", "l3", "q11", "q22", "q33", "q12", "q13", "q23"],
        "axis_order": ["x", "y"],
        "noise_box": "At the exact DFT rotor witness, native |noise|<=eta projects inside caps (7,16,16,16,4,4,4,4,4,4) eta per axis. This discards correlations and omits rotor, truncation, and arithmetic errors.",
        "certificate": "Each exact primal w satisfies J^T w=e_i. Each exact dual v satisfies |Jv|<=caps. Therefore v_i<=min_w sum caps_j |w_j|<=sum caps_j |w_j|. Every bracket is checked using exact rationals.",
        "cases": cases,
        "fixed_epsilon_one_left_inverse_all_epsilon_upper": fixed_chart,
    }
    output = directory / "sensitivity.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(str(output))


if __name__ == "__main__":
    main()
