"""Exact algebraic control of the two-axis quadratic jet at normal incidence.

No optical forward evaluations, fitted observations, or archive inputs.
The beam columns come from total-degree-three Snell/intersection expansions.
All numerical constants are exact Sympy rationals; a modular minor proves
rank over Q without relying on floating-point singular values.
"""
from __future__ import annotations

import os

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import json
from pathlib import Path

import sympy as sp


def check_local_series():
    """Independently derive the recurrence's two local series from exact laws."""
    eps, pin, cubic, tilt = sp.symbols("eps pin cubic tilt")
    index = sp.symbols("index", positive=True)
    air = eps * pin + eps**3 * cubic
    sine_tilt = eps * tilt
    q = air * sp.sqrt(1 - sine_tilt**2) + sp.sqrt(index**2 - air**2) * sine_tilt
    exact_outgoing = q * sp.sqrt(1 - sine_tilt**2) - sp.sqrt(1 - q**2) * sine_tilt
    outgoing_series = sp.series(exact_outgoing, eps, 0, 4).removeO().expand()
    expected = eps * (pin + (index - 1) * tilt) + eps**3 * (
        cubic
        + (index - 1) * pin**2 * tilt / (2 * index)
        + (index - 1) * pin * tilt**2
        + index * (index - 1) * tilt**3 / 2
    )
    assert sp.simplify(outgoing_series - expected) == 0

    pos, x1, x2, x3, g1, g3, o1, o3, ell = sp.symbols("pos x1 x2 x3 g1 g3 o1 o3 ell")
    x = pos + eps * x1 + eps**2 * x2 + eps**3 * x3
    tg, to = eps * g1 + eps**3 * g3, eps * o1 + eps**3 * o3
    m = eps * tilt / sp.sqrt(1 - eps**2 * tilt**2)
    exact_position = (x + 3 * tg) * (1 - m * to) / (1 - m * tg) + ell * to
    position_series = sp.series(exact_position, eps, 0, 4).removeO().expand()
    expected_position = (
        pos
        + eps * (x1 + 3 * g1 + ell * o1)
        + eps**2 * (x2 + pos * tilt * (g1 - o1))
        + eps**3 * (x3 + 3 * g3 + ell * o3 + (x1 + 3 * g1) * tilt * (g1 - o1))
    )
    assert sp.simplify(position_series - expected_position) == 0


def normal_jet(amplitudes, glasses, distance, gap, position):
    """[constant, three linear, three square, three mixed coefficients]."""
    c = [n - 1 for n in glasses]
    b = [a * ci for a, ci in zip(amplitudes, c)]
    lever = [
        distance + 2 * gap + 3 / glasses[1] + 3 / glasses[2],
        distance + gap + 3 / glasses[2],
        distance,
    ]
    return sp.Matrix(
        [position]
        + [b[i] * lever[i] for i in range(3)]
        + [-position * amplitudes[i] ** 2 * c[i] for i in range(3)]
        + [
            -position * b[i] * b[j] / glasses[j]
            for i, j in ((0, 1), (0, 2), (1, 2))
        ]
    )


def normal_beam_column(amplitudes, glasses, distance, gap, position):
    """Exact derivative in sigma=sin(beam angle) of the quadratic tilt jet.

    P1/P3 are degree-one/three parts of incoming air direction sine.
    X1/X2/X3 are homogeneous degrees of position at the flat entry plane;
    the zeroth-order position remains the source position throughout.
    """
    sigma, u1, u2, u3 = sp.symbols("sigma u1 u2 u3")
    u = (u1, u2, u3)
    p1, p3 = sigma, sp.S.Zero
    x1, x2, x3 = 6 * sigma, sp.S.Zero, 3 * sigma**3
    for a, n, rotor, ell in zip(
        amplitudes, glasses, u, (gap, gap, distance)
    ):
        s, contrast = a * rotor, n - 1
        po1 = p1 + contrast * s
        po3 = (
            p3
            + contrast * p1**2 * s / (2 * n)
            + contrast * p1 * s**2
            + n * contrast * s**3 / 2
        )
        tg1 = p1 / n
        tg3 = p3 / n + p1**3 / (2 * n**3)
        to1 = po1
        to3 = po3 + po1**3 / 2
        r2 = s * (tg1 - to1)
        new_x1 = x1 + 3 * tg1 + ell * to1
        new_x2 = x2 + position * r2
        new_x3 = x3 + 3 * tg3 + ell * to3 + (x1 + 3 * tg1) * r2
        p1, p3 = map(sp.expand, (po1, po3))
        x1, x2, x3 = map(sp.expand, (new_x1, new_x2, new_x3))
    derivative = sp.Poly(
        sp.diff(x1 + x2 + x3, sigma).subs(sigma, 0), *u
    )
    monomials = [1, *u, *(t**2 for t in u), u1 * u2, u1 * u3, u2 * u3]
    return sp.Matrix([derivative.coeff_monomial(m) for m in monomials])


def rational_mod(value, prime):
    numerator, denominator = sp.fraction(value)
    assert int(denominator) % prime != 0
    return int(numerator) * pow(int(denominator), -1, prime) % prime


def independent_rows_mod(matrix, prime):
    """Pivot columns of matrix.T select a full-rank row minor."""
    work = [
        [rational_mod(matrix[j, i], prime) for j in range(matrix.rows)]
        for i in range(matrix.cols)
    ]
    rank, selected = 0, []
    for col in range(matrix.rows):
        pivot = next(
            (row for row in range(rank, matrix.cols) if work[row][col]), None
        )
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        inv = pow(work[rank][col], -1, prime)
        work[rank] = [v * inv % prime for v in work[rank]]
        for row in range(matrix.cols):
            if row == rank:
                continue
            factor = work[row][col]
            work[row] = [
                (x - factor * y) % prime
                for x, y in zip(work[row], work[rank])
            ]
        selected.append(col)
        rank += 1
        if rank == matrix.cols:
            break
    return selected


def determinant_mod(matrix, prime):
    work = [
        [rational_mod(matrix[i, j], prime) for j in range(matrix.cols)]
        for i in range(matrix.rows)
    ]
    determinant = 1
    for col in range(len(work)):
        pivot = next((row for row in range(col, len(work)) if work[row][col]), None)
        if pivot is None:
            return 0
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            determinant = -determinant
        value = work[col][col]
        determinant = determinant * value % prime
        inv = pow(value, -1, prime)
        for row in range(col + 1, len(work)):
            factor = work[row][col] * inv % prime
            for j in range(col, len(work)):
                work[row][j] = (work[row][j] - factor * work[col][j]) % prime
    return determinant % prime


def main():
    check_local_series()
    a = sp.symbols("A1 A2 A3")
    n = sp.symbols("n1 n2 n3")
    distance, gap, px, py = sp.symbols("d g px py")
    shape = (*a, *n, distance, gap, px, py)
    values = (
        sp.Rational(1, 10), sp.Rational(1, 8), -sp.Rational(1, 12),
        sp.Rational(7, 5), sp.Rational(3, 2), sp.Rational(8, 5),
        sp.Integer(100), sp.Integer(6), sp.Integer(2), -sp.Integer(3),
    )
    substitutions = dict(zip(shape, values))
    jet = normal_jet(a, n, distance, gap, px).col_join(
        normal_jet(a, n, distance, gap, py)
    )
    shape_jacobian = jet.jacobian(shape).subs(substitutions)
    beam_x = normal_beam_column(values[:3], values[3:6], values[6], values[7], values[8])
    beam_y = normal_beam_column(values[:3], values[3:6], values[6], values[7], values[9])
    jacobian = shape_jacobian.row_join(beam_x.col_join(sp.zeros(10, 1))).row_join(
        sp.zeros(10, 1).col_join(beam_y)
    )

    # Independent low-degree identities within the beam columns.
    total_flat_length = 6 + values[6] + 2 * values[7] + sum(3 / z for z in values[3:6])
    for beam, source in ((beam_x, values[8]), (beam_y, values[9])):
        assert beam[0] == total_flat_length
        for i in range(3):
            expected = -source * values[i] * (values[3 + i] - 1) / values[3 + i]
            assert sp.cancel(beam[1 + i] - expected) == 0

    prime = 1_000_000_007
    selected = independent_rows_mod(jacobian, prime)
    assert len(selected) == 12, selected
    minor = jacobian.extract(selected, range(12))
    residue = determinant_mod(minor, prime)
    assert residue != 0

    names = [str(v) for v in shape] + ["sigma_x", "sigma_y"]
    coefficient_names = ["p", "l1", "l2", "l3", "q11", "q22", "q33", "q12", "q13", "q23"]
    output_names = [f"{axis}:{c}" for axis in ("x", "y") for c in coefficient_names]
    payload = {
        "scope": "exact two-axis center quadratic jet; no finite-record inversion or optical recovery",
        "exact_local_series_checks": {"snell_to_degree_three": True, "intersection_to_degree_three": True},
        "result": "rank 12 over Q at the stated normal-incidence rational witness",
        "parameters": dict(zip(names, [str(v) for v in values] + ["0", "0"])),
        "jacobian_shape": list(jacobian.shape),
        "prime": prime,
        "selected_output_rows_zero_based": selected,
        "selected_outputs": [output_names[i] for i in selected],
        "selected_minor_determinant_mod_prime": residue,
        "jacobian_exact_rational": [
            [str(jacobian[i, j]) for j in range(jacobian.cols)]
            for i in range(jacobian.rows)
        ],
        "conclusion": "An analytic 12-coordinate local inverse exists on an open neighborhood of this witness, including unknown nonzero beam incidence. Neighborhood size, native-record extraction and basin entry are not certified here.",
    }
    output = Path(__file__).resolve().parent / "results" / "quadratic_physical_2026_09_22" / "rank.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "rank": len(selected),
        "minor_determinant_mod_prime": residue,
        "selected_outputs": payload["selected_outputs"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
