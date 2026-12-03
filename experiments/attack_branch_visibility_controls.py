#!/usr/bin/env python3
"""Free-polynomial and exact rational checks for the final-exit field lemma.

No optical modules, scan samples, full traces, optical inverse decisions or
archive records are used. The nonsquareness proof is mathematical; these
controls verify its displayed polynomial identities and rational inequalities.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

from attack_exact_ambiguity_controls import Poly


ROOT = Path(__file__).resolve().parents[1]


def run_controls():
    polynomial_results = []
    rational_results = []

    def polynomial_check(name, expression, zero=True):
        vanishes = not expression.coefficients
        if vanishes != zero:
            raise AssertionError(name)
        polynomial_results.append({"name": name, "passed": True,
                                   "expected_zero": zero,
                                   "remaining_terms": len(expression.coefficients)})

    def rational_check(name, condition):
        if not condition:
            raise AssertionError(name)
        rational_results.append({"name": name, "passed": True})

    s, c, h, chi, e, d, m, p, g = [Poly.variable(i, 9) for i in range(9)]
    norm = c*c+s*s
    u, t = c*h-s*chi, s*h+c*chi
    a = d-m*e
    polynomial_check("Möbius inverse denominator identity", c*u+s*t-h-h*(norm-1))
    polynomial_check("Möbius inverse numerator identity", c*t-s*u-chi-chi*(norm-1))
    polynomial_check("Möbius root reconstruction", h*(c*t-s*u)-chi*(c*u+s*t))
    determinant_q = (-s)*(s*h)-(c*h)*c
    polynomial_check("slope Möbius determinant", determinant_q+h*norm)
    determinant_y = (e*c-a*s)*(s*h)-(h*(e*s+a*c))*c
    polynomial_check("position Möbius determinant", determinant_y+a*h*norm)
    polynomial_check("wrong determinant sign detected", determinant_y-a*h*norm, zero=False)
    u_minus, t_minus = c*h+s*chi, s*h-c*chi
    polynomial_check("conjugate difference numerator",
                     u*t_minus-u_minus*t+2*h*chi*norm)
    residual_e = p+3*g-e*(1-m*g)
    polynomial_check("position coefficient numerator",
                     a*(1-m*g)-(d-m*(p+(3+d)*g))-m*residual_e)

    x, b, n, r = [Poly.variable(i, 4) for i in range(4)]
    relation_norm = x*x+b*b-n*n
    relation_root = r*r-n*n+1
    for sign in [1, -1]:
        c_num, s_num = x-sign*b*r, b+sign*x*r
        polynomial_check(f"critical circle identity sign {sign}",
                         c_num*c_num+s_num*s_num-n**4
                         -relation_norm*(1+r*r)-n*n*relation_root)
        polynomial_check(f"critical tangential identity sign {sign}",
                         c_num*x+s_num*b-n*n-relation_norm)
        polynomial_check(f"critical nonzero tangent derivative sign {sign}",
                         c_num*b-s_num*x+sign*r*n*n+sign*r*relation_norm)
    polynomial_check("critical normal average", (b+x*r)+(b-x*r)-2*b)

    v = Poly.variable(0, 1)
    polynomial_check("uniform critical normal separation factorization",
                     v-1-Q(1,9)*v*v-(Q(17,27)*v-1)-Q(1,9)*v*(Q(10,3)-v))

    n0, a0, s0 = [Poly.variable(i, 3) for i in range(3)]
    polynomial_check("outside-prior square counterexample identity",
                     1-n0*n0*s0*s0-n0*n0*(a0*a0-s0*s0)-(1-n0*n0*a0*a0))

    rational_check("positive index contrast", Q(13,10)**2 > 1)
    rational_check("index square lower bound", Q(13,10)**2 == Q(169,100))
    rational_check("index square upper bound", Q(181,100)**2 < Q(10,3))
    rational_check("strict critical separation margin",
                   Q(17,27)*Q(169,100)-1 == Q(173,2700) > 0)
    rational_check("original wedge amplitude outer bound", 18*Q(22,7)/180 < Q(1,3))
    rational_check("other-axis cosine radicand positive for real critical s",
                   1-Q(1,3)**2 > 0)
    rational_check("positive original detector distance", 50 > 0)
    rational_check("counterexample index lies in original range", Q(13,10) < Q(3,2) < Q(9,5))
    rational_check("counterexample cancels transmitted radical", Q(3,2)*Q(2,3) == 1)
    rational_check("counterexample amplitude is outside original bound", Q(2,3) > Q(1,3))

    return {
        "passed": True,
        "exact_polynomial_checks": len(polynomial_results),
        "exact_rational_checks": len(rational_results),
        "polynomial_results": polynomial_results,
        "rational_results": rational_results,
        "optical_evaluations": 0,
        "optical_inverse_decisions": 0,
        "archive_records_read": 0,
        "nonsquareness_status": "Mathematical proof in note; constituent identities/inequalities checked.",
        "scope": "Fixed real upstream state; independent complexified nonzero final rotor.",
        "scope_limit": "No reconstruction of upstream field and no finite-data identifiability claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = run_controls()
    bindings = [
        "experiments/attack_branch_visibility_controls.py",
        "experiments/attack_exact_ambiguity_controls.py",
        "paper/ATTACK_BRANCH_VISIBILITY_2026_09_17.md",
        "risley_lattice/fmodel.py",
        "risley_lattice/exact_prior.py",
    ]
    report["source_hashes"] = {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in bindings
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print(json.dumps({"output": str(output.resolve()), "passed": report["passed"],
                          "exact_polynomial_checks": report["exact_polynomial_checks"],
                          "exact_rational_checks": report["exact_rational_checks"]}, sort_keys=True))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
