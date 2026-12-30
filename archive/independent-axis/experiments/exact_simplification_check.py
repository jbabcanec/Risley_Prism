"""Exact algebra controls for prior-based optical simplification.

No optical parameter point is constructed or evaluated. The checks use free
polynomial identities and rational comparisons only.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time

from exact_optical_identity_check import polynomial_class


ROOT = Path(__file__).resolve().parents[1]


def main():
    started = time.perf_counter(); P = polynomial_class()
    Q,V,B,X,H,E,m,b,n,Z = (P.variable(i) for i in range(10))
    A = Q*X+V*B; r = Q*Q+V*V
    checks = []

    def identity(name, expression):
        assert not expression.terms, name
        checks.append(dict(name=name, exact_zero=True))

    identity('forward_case_auxiliary_identity',
             Q*Q*X*X-A*A+2*V*A*B-V*V*B*B)
    identity('forward_squared_comparison_modulo_exit_root',
             Q*Q*E*E-V*V*A*A-r*(Q*Q*H-A*A)
             -Q*Q*(E*E+A*A-r*H))
    identity('flat_entry_radicand_from_positive_vertical_square',
             n*n*(X*X+Z*Z)-X*X-((n*n-1)*(X*X+Z*Z)+Z*Z))
    H0 = 1+b*b
    raw = (1+m*m)*H0-(b+m*B)*(b+m*B)
    reduced = 1-2*m*b*B+m*m*(b*b-(n*n-1)*H0)
    identity('first_exit_radicand_modulo_flat_root',
             raw-reduced+m*m*(B*B-n*n*H0+b*b))
    identity('first_flat_radicand_rearrangement',
             n*n*(1+b*b)-b*b-(n*n+(n*n-1)*b*b))
    identity('norm_identity_for_two_complex_factors',
             (Q*X-V*B)*(Q*X-V*B)+(Q*B+V*X)*(Q*B+V*X)
             -(Q*Q+V*V)*(X*X+B*B))

    nu = F(181,100)
    glass_lo = F(5854679515581645,4503599627370496)
    glass_hi = F(8106479329266893,4503599627370496)
    assert F(13,10) <= glass_lo < glass_hi <= nu
    first_B_upper_square = (5*nu*nu-1)/4
    first_E_lower = 1-F(2,3)-F(5,36)*(nu*nu-1)
    assert first_B_upper_square == F(153805,40000) < 4
    assert first_E_lower == F(413,24000) > 0
    assert F(69,100) > F(4,5)**2
    assert F(4,5)-F(1,3) == F(7,15) > 0
    paths = ['paper/EXACT_SIMPLIFICATION_LEMMAS.md',
             'experiments/exact_simplification_check.py',
             'experiments/exact_optical_identity_check.py',
             'risley_lattice/algebraic_graph.py']
    result = dict(passed=True,seconds=time.perf_counter()-started,
        polynomial_identities=checks,
        rational_checks=dict(original_glass_prior_contained=True,
            first_B_upper_square=[first_B_upper_square.numerator,first_B_upper_square.denominator],
            first_exit_radicand_over_Q_square_lower=[first_E_lower.numerator,first_E_lower.denominator],
            intersection_denominator_over_sqrt_H_lower=[7,15]),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        scope='Exact identities and rational constants for the accompanying inequality proof; no proof-assistant verification or point trace',
        optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0,
        polynomial_point_evaluations=0)
    destination = ROOT/'experiments/results/universal_symbolic_2026_09_16/exact_simplification_check.json'
    destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
