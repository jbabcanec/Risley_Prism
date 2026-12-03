"""Exact bounded-error tangent sensitivity of the zero-source cubic jet.

Uses saved exact rank data and the audited beam-column recurrence.
No optical observations or numerical optical recovery calls.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from itertools import product
from pathlib import Path

import sympy as sp

from quadratic_jet_rank_control import normal_beam_column, normal_jet
from quadratic_jet_sensitivity_control import certify_row, highest_degree_lower_directions


def main():
    folder = Path(__file__).resolve().parent / "results" / "quadratic_physical_2026_09_22"
    rank = json.loads((folder / "cubic_rank.json").read_text(encoding="utf-8"))
    values = [sp.Rational(v) for v in rank["shape8_values"]]
    odd = sp.Matrix([[sp.Rational(v) for v in row] for row in rank["odd_jacobian_exact"]])
    beam = normal_beam_column(values[:3], values[3:6], values[6], values[7], 0)
    source = normal_jet(values[:3], values[3:6], values[6], values[7], 1)
    powers = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
              (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    powers += [tuple(v) for v in rank["odd_output_powers"][3:]]
    jacobian = sp.zeros(40, 12)
    for axis in range(2):
        for index in range(13):
            target = axis * 20 + (index + 1 if index < 3 else index + 7)
            for j in range(8):
                jacobian[target, j] = odd[index, j]
        for index in (0, 4, 5, 6, 7, 8, 9):
            jacobian[axis * 20 + index, 8 + axis] = source[index]
            jacobian[axis * 20 + index, 10 + axis] = beam[index]

    # Derive the degree-four Chebyshev-to-Taylor measurement-error caps.
    # At the declared DFT witness the Chebyshev left-inverse row has l1
    # norm <=2^(number of nonzero indices).
    u = sp.symbols("u1 u2 u3")
    caps = [sp.S.Zero] * len(powers)
    for degrees in product(range(5), repeat=3):
        if sum(degrees) > 4:
            continue
        polynomial = sp.Poly(sp.prod(sp.chebyshevt(v, t) for v, t in zip(degrees, u)), *u)
        row_cap = 2 ** sum(v != 0 for v in degrees)
        for i, power in enumerate(powers):
            caps[i] += row_cap * abs(polynomial.coeff_monomial(power))
    assert caps == [25] + [16] * 3 + [36] * 6 + [8] * 10
    caps *= 2
    degree = [sum(v) for v in powers] * 2
    scale = [sp.Rational(1, 10), sp.Rational(1, 8), sp.Rational(1, 12)] + [sp.Rational(1, 2)] * 3
    scale += [sp.Integer(100), sp.Integer(10), sp.Integer(10), sp.Integer(10), sp.Rational(1, 10), sp.Rational(1, 10)]
    names = ["alpha1", "alpha2", "alpha3", "n1", "n2", "n3", "d", "g", "px", "py", "sigma_x", "sigma_y"]
    asymptotic_lower = highest_degree_lower_directions(jacobian, scale, degree, top_degree=3, top_cap=8)
    cases = []
    for epsilon in (sp.S.One, sp.Rational(1, 2), sp.Rational(1, 4)):
        weights = [cap / epsilon**power for cap, power in zip(caps, degree)]
        bounds = []
        for i, name in enumerate(names):
            certificate = certify_row(jacobian, scale, weights, i)
            certificate["parameter"] = name
            certificate["highest_degree_only_lower_direction"] = asymptotic_lower[i]
            bounds.append(certificate)
        cases.append({"epsilon_exact": str(epsilon), "bounds": bounds})
        print(json.dumps({
            "epsilon": str(epsilon),
            "parameter_upper_bounds": {item["parameter"]: item["upper"] for item in bounds},
            "max_relative_bracket_gap": max(item["relative_bracket_gap"] for item in bounds),
        }))
    fixed_upper = []
    for item in cases[0]["bounds"]:
        primal = [sp.Rational(v) for v in item["primal_left_inverse_row_exact"]]
        coefficients = [sum(abs(primal[j]) * caps[j] for j in range(40) if degree[j] == power) for power in range(4)]
        fixed_upper.append({
            "parameter": item["parameter"],
            "gain_polynomial_in_inverse_epsilon_exact": [str(v) for v in coefficients],
            "gain_polynomial_in_inverse_epsilon": [float(v) for v in coefficients],
        })
    payload = {
        "scope": "Exact minimax tangent sensitivity in an independent projected-coefficient noise box at zero source and zero beam. No nonlinear or native-record lower bound is claimed.",
        "source_rank_input": "cubic_rank.json",
        "parameter_order": names,
        "source_positions": ["0", "0"],
        "beam_sines": ["0", "0"],
        "axis_coefficient_powers": [list(v) for v in powers],
        "axis_projection_noise_caps_exact": [str(v) for v in caps[:20]],
        "jacobian_exact": [[str(jacobian[i, j]) for j in range(12)] for i in range(40)],
        "certificate": "Each exact primal obeys J^T w=e_i and each exact dual obeys |Jv|<=caps. Their objectives bound the minimax linearized coefficient-box constant.",
        "cases": cases,
        "fixed_epsilon_one_left_inverse_all_epsilon_upper": fixed_upper,
    }
    output = folder / "cubic_sensitivity.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(str(output))


if __name__ == "__main__":
    main()
