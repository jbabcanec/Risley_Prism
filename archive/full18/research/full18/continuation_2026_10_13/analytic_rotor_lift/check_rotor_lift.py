"""Exact algebraic checks of the shared rotor compiler, with no scanner truth."""
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json
import sympy as sp

from rotor_lift import (choose_radix, RotorPlan, power, multiply, unit_rotation,
                        chart_from_speed, half_power_polynomials,
                        evaluate_polynomial, link_terms)


def run():
    v, w = sp.symbols("v w", real=True)
    plan = choose_radix(200)
    assert (plan.radix, plan.maximum_digit_sum) == (16, 19)
    a_coeff, b_coeff = half_power_polynomials(plan.radix)
    a = evaluate_polynomial(a_coeff, v)
    b = evaluate_polynomial(b_coeff, v)
    assert sp.expand(a * a + b * b - (1 + v * v) ** plan.radix) == 0

    # Link => the intended giant rotation, polynomially, without divisions.
    ideal_checks = 0
    for sigma, link in ((1, a * w - b), (-1, b * w + a)):
        real = sigma * (1 - w * w) * (a * a + b * b) - (a * a - b * b) * (1 + w * w)
        imag = sigma * 2 * w * (a * a + b * b) - 2 * a * b * (1 + w * w)
        for value in (real, imag):
            assert sp.div(value, link, w)[1].expand() == 0
            ideal_checks += 1
        assert sp.Poly(link, v, w).total_degree() <= 17

    # General circle atlas proof, including points excluded by one chart.
    x, y = sp.symbols("x y", real=True)
    atlas_checks = 0
    for sigma in (-1, 1):
        ratio = y / (sigma + x)
        for value, target in ((sigma * (1 - ratio ** 2) / (1 + ratio ** 2), x),
                              (sigma * 2 * ratio / (1 + ratio ** 2), y)):
            numerator = sp.together(value - target).as_numer_denom()[0]
            assert sp.div(numerator, x * x + y * y - 1, x)[1].expand() == 0
            atlas_checks += 1

    # Rational speeds lie in the native arc: |v|<=.6<tan(7*pi/40).
    cases = [Q(0), Q(1, 101), Q(-1, 17), Q(1, 5), Q(-2, 5), Q(3, 5), Q(-3, 5)]
    rotation_checks = tilt_checks = pivot_checks = 0
    signs_used = set()
    for speed in cases:
        sigma, giant = chart_from_speed(speed, plan.radix)
        signs_used.add(sigma)
        aa, bb = evaluate_polynomial(a_coeff, speed), evaluate_polynomial(b_coeff, speed)
        pivot = aa if sigma == 1 else bb
        assert 2 * pivot * pivot >= (1 + speed * speed) ** plan.radix
        assert sum(Q(c) * speed ** vp * giant ** wp for vp, wp, c in link_terms(plan.radix, sigma)) == 0
        pivot_checks += 1
        for k in range(200):
            expected = power(unit_rotation(speed), k)
            assert plan.lifted_rotation(speed, giant, sigma, k) == expected
            rotation_checks += 1
            for slope, phase in ((Q(0), Q(1, 20)), (Q(-1, 4), Q(-1, 10)), (Q(1, 5), Q(1, 8))):
                numerator, denominator = plan.tilt_fraction(slope, phase, speed, giant, sigma, k)
                reference = multiply(unit_rotation(phase), expected)
                assert denominator > 0
                assert tuple(value / denominator for value in numerator) == tuple(slope * value for value in reference)
                tilt_checks += 1
    assert signs_used == {-1, 1}

    # Zero speed, giant-node -1, and the overlap at both +/-i. These
    # direct circle tests are not scanner-prior examples or observed data.
    assert unit_rotation(0) == (1, 0)
    assert tuple(-a for a in unit_rotation(0)) == (-1, 0)
    for boundary in (-1, 1):
        assert unit_rotation(boundary) == tuple(-a for a in unit_rotation(-boundary))
    for count in (1, 2, 17, 200):
        p = choose_radix(count)
        for k in range(count):
            q, r = p.digits(k)
            assert k == q * p.radix + r
            assert -((p.radix - 1) // 2) <= r <= p.radix // 2

    score_checks = 0
    for count in range(1, 45):
        for radix in range(1, count + 1):
            p = RotorPlan(count, radix)
            assert p.maximum_digit_sum == max(q + abs(r) for q, r in
                                               map(p.digits, range(count)))
            score_checks += 1

    result = {"status": "PASS", "scope": "exact rotor representation and degree accounting; no full inverse execution",
              "symbolic_link_identities": ideal_checks,
              "symbolic_circle_atlas_identities": atlas_checks,
              "exact_sample_rotation_checks": rotation_checks,
              "exact_signed_zero_wedge_tilt_checks": tilt_checks,
              "exact_pivot_checks": pivot_checks,
              "exact_radix_score_checks": score_checks,
              "bounds": plan.bounds()}
    result["source_sha256"] = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ("rotor_lift.py", "check_rotor_lift.py")}
    Path(__file__).with_name("checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
