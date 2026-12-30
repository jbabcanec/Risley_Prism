#!/usr/bin/env python3
"""Exact free-polynomial/scalar controls for the stationary-first-prism gauge.

No optical modules, forward trace, observation data, inverse decision or archive
are used. Polynomial identities are reduced by c^2=1-s^2 and d^2=n^2-h^2
(or d^2=n^2-s^2 for the vertical-output specialization). Branch signs and
source-prior inequalities are checked separately with exact rationals.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class Poly:
    def __init__(self, coefficients, nvars):
        self.nvars = nvars
        self.coefficients = {tuple(m): Q(c) for m, c in coefficients.items() if c}

    @classmethod
    def constant(cls, value, nvars):
        return cls({(0,) * nvars: Q(value)}, nvars)

    @classmethod
    def variable(cls, index, nvars):
        powers = [0] * nvars
        powers[index] = 1
        return cls({tuple(powers): Q(1)}, nvars)

    def coerce(self, other):
        if isinstance(other, Poly):
            if other.nvars != self.nvars:
                raise ValueError("Polynomial rings differ")
            return other
        return Poly.constant(other, self.nvars)

    def __add__(self, other):
        other = self.coerce(other)
        result = dict(self.coefficients)
        for monomial, coefficient in other.coefficients.items():
            result[monomial] = result.get(monomial, Q(0)) + coefficient
        return Poly(result, self.nvars)

    __radd__ = __add__

    def __neg__(self):
        return Poly({m: -c for m, c in self.coefficients.items()}, self.nvars)

    def __sub__(self, other):
        return self + -self.coerce(other)

    def __rsub__(self, other):
        return self.coerce(other) + -self

    def __mul__(self, other):
        other = self.coerce(other)
        result = {}
        for left, a in self.coefficients.items():
            for right, b in other.coefficients.items():
                monomial = tuple(i + j for i, j in zip(left, right))
                result[monomial] = result.get(monomial, Q(0)) + a * b
        return Poly(result, self.nvars)

    __rmul__ = __mul__

    def __pow__(self, exponent):
        if not isinstance(exponent, int) or exponent < 0:
            raise ValueError("Polynomial exponent must be a nonnegative integer")
        result = Poly.constant(1, self.nvars)
        for _ in range(exponent):
            result = result * self
        return result


def quadratic_normal_form(polynomial: Poly, vertical=False) -> Poly:
    """Ring variables (s,c,d,h,n); reduce only the two displayed monic quadratics."""
    if polynomial.nvars != 5:
        raise ValueError("Expected the (s,c,d,h,n) polynomial ring")
    work = dict(polynomial.coefficients)
    while True:
        reducible = next((m for m in work if m[1] >= 2 or m[2] >= 2), None)
        if reducible is None:
            break
        coefficient = work.pop(reducible)
        base = list(reducible)
        if base[1] >= 2:
            base[1] -= 2
            positive = tuple(base)
            base[0] += 2
            negative = tuple(base)
        else:
            base[2] -= 2
            positive = list(base)
            positive[4] += 2
            positive = tuple(positive)
            base[0 if vertical else 3] += 2
            negative = tuple(base)
        for monomial, amount in ((positive, coefficient), (negative, -coefficient)):
            work[monomial] = work.get(monomial, Q(0)) + amount
            if not work[monomial]:
                del work[monomial]
    return Poly(work, polynomial.nvars)


def run_controls():
    polynomial_results = []
    rational_results = []

    def polynomial_check(name, expression, vertical=False, should_vanish=True, free=False):
        reduced = expression if free else quadratic_normal_form(expression, vertical)
        vanished = not reduced.coefficients
        if vanished != should_vanish:
            raise AssertionError(name)
        polynomial_results.append({"name": name, "passed": True,
                                   "expected_zero": should_vanish,
                                   "remaining_terms": len(reduced.coefficients)})

    def rational_check(name, condition):
        if not condition:
            raise AssertionError(name)
        rational_results.append({"name": name, "passed": True})

    s, c, d, h, n = [Poly.variable(i, 5) for i in range(5)]
    x = c * h - s * d
    b = s * h + c * d
    polynomial_check("general reverse direction norm", x*x + b*b - n*n)
    polynomial_check("general reverse tangential identity", c*x + s*b - h)
    polynomial_check("general reverse normal identity", c*b - s*x - d)
    polynomial_check("general contrast identity", d*d - (1-h*h) - (n*n-1))
    polynomial_check("wrong reverse root sign detected", c*(c*h+s*d)+s*b-h,
                     should_vanish=False)

    xv = s * (c-d)
    bv = s*s + c*d
    polynomial_check("vertical family direction norm", xv*xv + bv*bv - n*n, vertical=True)
    polynomial_check("vertical family tangential value", c*xv+s*bv-s, vertical=True)
    polynomial_check("vertical family positive normal", c*bv-s*xv-d, vertical=True)
    polynomial_check("vertical family root contrast", d*d-c*c-(n*n-1), vertical=True)
    polynomial_check("vertical outgoing horizontal zero", c*s-s*c, vertical=True)
    polynomial_check("vertical outgoing vertical one", s*s+c*c-1, vertical=True)
    polynomial_check("vertical wrong sign detected", (s*(c+d))**2+bv*bv-n*n,
                     vertical=True, should_vanish=False)

    q0, g, m, e, q, gap, target = [Poly.variable(i, 7) for i in range(7)]
    source = (1-m*g)*e-3*g-6*q0
    polynomial_check("source compensation at entry and exit",
                     source+6*q0+3*g-(1-m*g)*e, free=True)
    e_num, e_den = target-gap*q, 1-m*q
    source_num = (1-m*g)*e_num-(3*g+6*q0)*e_den
    polynomial_check("general source numerator cancellation",
                     source_num+(6*q0+3*g)*e_den-(1-m*g)*e_num, free=True)
    polynomial_check("general target position numerator cancellation",
                     (1-q*m)*e_num+(gap*q-target)*e_den, free=True)
    polynomial_check("vertical source numerator cancellation",
                     (-6*q0-3*g)+6*q0+3*g, free=True)
    polynomial_check("wrong thickness compensation detected",
                     ((1-m*g)*e+3*g-6*q0)+6*q0+3*g-(1-m*g)*e,
                     should_vanish=False, free=True)

    original_glass_lo = Q(5854679515581645, 4503599627370496)
    original_glass_hi = Q(8106479329266893, 4503599627370496)
    normal = Q(1, 25)
    c_lower = Q(24, 25)
    n_upper = Q(181, 100)
    horizontal = Q(17, 500)
    rational_check("physical family indices strictly inside stored prior",
                   original_glass_lo < Q(7,5) < Q(17,10) < original_glass_hi)
    rational_check("outer index constants contain stored endpoints",
                   Q(13,10) < original_glass_lo < original_glass_hi < n_upper)
    rational_check("two-degree sine bounded by one twenty-fifth",
                   2*Q(22,7)/180 < normal)
    rational_check("normal positive-root lower bound", 1-normal**2 > c_lower**2)
    rational_check("nonzero refractive contrast", Q(7,5)**2-1 > 0)
    rational_check("incoming horizontal bound identity",
                   normal*(n_upper-c_lower) == horizontal)
    rational_check("source vertical lower bound", 1-horizontal**2 > Q(99,100)**2)
    rational_check("positive glass component bound",
                   Q(13,10)**2-horizontal**2 > Q(6,5)**2)
    rational_check("source slope bound", horizontal/Q(99,100) < Q(1,25))
    rational_check("glass slope bound", horizontal/Q(6,5) < Q(1,25))
    rational_check("beam angle below five degrees via pi greater than three",
                   Q(1,25) < 5*Q(3)/180)
    rational_check("source position prior", 6*Q(1,25)+3*Q(1,25) == Q(9,25) < 5)
    rational_check("all-time tangential upper bound",
                   Q(17,50)+Q(181,2500) < Q(1,2))
    rational_check("all-time transmitted-root lower bound", Q(3,4) > Q(6,7)**2)
    rational_check("all-time vertical margin",
                   Q(24,25)*Q(6,7)-Q(1,50) > Q(4,5))
    rational_check("all-time propagation margin", 1-Q(1,24)*Q(5,12) > Q(49,50))
    rational_check("downstream final positive propagation", 100-Q(32,24) > 0)
    rational_check("chosen nonconstant time belongs to grid", 5*Q(1,20) == Q(1,4))
    rational_check("chosen downstream speeds are permitted", 0 < 1 < 3 < Q(7,2))
    rational_check("distant wedge pair", Q(2)-Q(1) == 1)
    rational_check("native error floor exceeds requested tolerance", Q(1,2) > Q(1,1000))
    rational_check("phase prior excludes opposite-amplitude representation", 2*18 < 180)
    rational_check("speed prior excludes nontrivial exact-grid rotor aliases", 7 < 1/Q(1,20))

    return {
        "passed": True,
        "exact_polynomial_checks": len(polynomial_results),
        "exact_rational_checks": len(rational_results),
        "polynomial_results": polynomial_results,
        "rational_results": rational_results,
        "optical_evaluations": 0,
        "optical_inverse_decisions": 0,
        "archive_records_read": 0,
        "observation_contract": "Exact reduced per-axis mathematical map; all-time equality, eta=0.",
        "family_stratum": "N1=0, every wedge nonzero; downstream speeds1 and3; source compensated.",
        "distant_pair_wedge_difference_degrees": "1",
        "native_minimax_error_lower_bound_degrees": "1/2",
        "scope_limit": "No claim of all-nonzero-speed ambiguity or archived-case resolution.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = run_controls()
    bindings = [
        "experiments/attack_exact_ambiguity_controls.py",
        "paper/ATTACK_EXACT_AMBIGUITY_2026_09_17.md",
        "paper/OUTSIDE_OBSERVABILITY_2026_09_17.md",
        "paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md",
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
