"""Exact finite checks supporting R_broad_three_prism_theorem.md.

No optical records, inverse solves, statistical tests, or case batteries.
Endpoint checks are rational interval proofs of the inequalities used after
analytic monotonicity reduction. Polynomial checks concern formal variables.
These checks do not constitute a Lean formalization of the complete theorem.
"""
from __future__ import annotations

from fractions import Fraction as Q
from itertools import permutations
from math import isqrt, lcm
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.codex-deps'))
import sympy as sp


def sqrt_bounds(x: Q, bits: int = 100) -> tuple[Q, Q]:
    assert x >= 0
    scale = 1 << bits
    k = isqrt((x.numerator * scale * scale) // x.denominator)
    lo, hi = Q(k, scale), Q(k + 1, scale)
    assert lo * lo <= x < hi * hi
    return lo, hi


def integer_polynomial_info(expr):
    symbols = sorted(expr.free_symbols, key=str)
    poly = sp.Poly(expr, *symbols) if symbols else sp.Poly(expr, sp.Symbol('_'))
    den = lcm(*(int(c.q) for c in poly.coeffs()))
    return int(poly.total_degree()), sum(abs(int(c * den)) for c in poly.coeffs())


def graph_polynomials(permutation):
    A = sp.symbols('A0:3'); n = sp.symbols('n0:3')
    d, gap = sp.symbols('d gap')
    sigma = sp.symbols('sigma0:2'); pos = sp.symbols('pos0:2')
    u = sp.symbols('u0:3')
    params = list(A + n + (d, gap) + sigma + pos)
    eqs, guards, states = [], [], []
    for item in A:
        guards.extend([item + sp.Rational(31, 100), sp.Rational(31, 100) - item])
    for item in n:
        guards.extend([item - sp.Rational(13, 10), sp.Rational(9, 5) - item])
    guards += [d - 50, 200 - d, gap - 2, 15 - gap]
    for item in sigma:
        guards.extend([item + sp.Rational(423, 1000), sp.Rational(423, 1000) - item])
    for item in pos:
        guards.extend([item + 5, 5 - item])
    for axis in range(2):
        c0, t0, P0 = sp.symbols(f'c0_{axis} t0_{axis} P0_{axis}')
        states += [c0, t0, P0]
        eqs += [c0**2 + sigma[axis]**2 - 1, c0 * t0 - sigma[axis],
                P0 - pos[axis] - 6*t0]
        guards += [c0-sp.Rational(9,10), 1-c0, t0+2, 2-t0,
                   P0+1000, 1000-P0]
        previous_a, previous_P = sigma[axis], P0
        for j in range(3):
            variables = sp.symbols(' '.join(f'{name}_{axis}_{j}' for name in
                ['w','B','q','R','a','v','hf','t','lam','P']))
            w, B, q, R, a, v, hf, t, lam, P = variables
            states += list(variables)
            s = A[j] * u[permutation[j]]
            distance = gap if j < 2 else d
            eqs += [w*w+s*s-1, B*B+previous_a**2-n[j]**2,
                    q-previous_a*w-B*s, R*R+q*q-1,
                    a-q*w+R*s, v-R*w-q*s, hf-B*w+previous_a*s,
                    v*t-a, v*hf*lam-B*R,
                    B*P-lam*(B*previous_P+3*previous_a)-distance*B*t]
            limits = [(w,Q(99,100),Q(1)),(B,Q(1),Q(2)),
                      (q,Q(-1),Q(1)),(R,Q(4,5),Q(1)),
                      (a,Q(-1),Q(1)),(v,Q(4,5),Q(1)),
                      (hf,Q(1),Q(3)),(t,Q(-2),Q(2)),
                      (lam,Q(0),Q(3)),(P,Q(-1000),Q(1000))]
            for variable, lower, upper in limits:
                guards.extend([variable-sp.Rational(lower.numerator,lower.denominator),
                               sp.Rational(upper.numerator,upper.denominator)-variable])
            previous_a, previous_P = a, P
    assert len(params) == 12 and len(states) == 66
    return params, states, u, eqs, guards


def main():
    checks = []
    def check(condition, label):
        if not condition:
            raise AssertionError(label)
        checks.append(label)

    # Optical and layer-stripping identities at formal symbolic variables.
    incoming, Bsym, wsym, ssym, qsym, Rsym = sp.symbols('incoming B w s q R')
    qexpr=incoming*wsym+Bsym*ssym
    hexpr=Bsym*wsym-incoming*ssym
    aexpr=qsym*wsym-Rsym*ssym
    vexpr=Rsym*wsym+qsym*ssym
    check(sp.expand(qexpr**2+hexpr**2-(incoming**2+Bsym**2)*(wsym**2+ssym**2))==0,
          'internal and tangential norm identity')
    check(sp.expand(aexpr**2+vexpr**2-(qsym**2+Rsym**2)*(wsym**2+ssym**2))==0,
          'outgoing direction norm identity')
    check(sp.expand(wsym*vexpr-ssym*aexpr-Rsym*(wsym**2+ssym**2))==0,
          'position gain matches tilted-face geometry')
    F,T=sp.symbols('F T', real=True)
    det=(1+T**2)*F-T*(T/(F+1)-T)
    check(sp.factor(det-F*(1+T**2+T**2/(F+1)))==0,
          'gap and lateral-position readout has positive determinant')

    # Direction extrema on the full broad hardware intervals, after the
    # monotonicity reduction proved in the accompanying note.
    s, n = Q(31,100), Q(7,5)
    wlo, whi = sqrt_bounds(1-s*s)
    endpoints = []
    for incoming, target in [(Q(1,50),Q(1,6)),(Q(1,6),Q(1,3)),(Q(1,3),Q(1,2))]:
        Blo, Bhi = sqrt_bounds(n*n-incoming*incoming)
        qhi = incoming*whi+s*Bhi
        Rlo, _ = sqrt_bounds(1-qhi*qhi)
        out_hi = qhi*whi-s*Rlo
        check(qhi < Q(3,4), f'q upper for incoming {incoming}')
        check(out_hi < target, f'outgoing bound {target}')
        endpoints.append(dict(incoming=str(incoming), target=str(target),
                              q_upper=str(qhi), outgoing_upper=str(out_hi)))
    check(wlo > Q(19,20), 'w lower')
    check(s/wlo < Q(1,3), 'tilt slope upper')
    Blo, _ = sqrt_bounds(Q(13,10)**2-Q(1,3)**2)
    check(Blo > 1 and Blo*wlo-Q(1,3)*s > 1, 'B and face lower')
    check(1-Q(3,4)**2 > Q(1,2)**2, 'R lower')
    check(1-Q(1,2)**2 > Q(1,2)**2, 'vertical lower')
    for incoming, tau_max in [(Q(1,50),Q(1,60)),(Q(1,6),Q(2,15)),(Q(1,3),Q(4,15))]:
        check(incoming**2 < tau_max**2*(Q(13,10)**2-incoming**2),
              f'internal tangent bound {tau_max}')
    for outgoing, tan_max in [(Q(1,6),Q(1,5)),(Q(1,3),Q(3,8)),(Q(1,2),Q(3,5))]:
        check(outgoing**2 < tan_max**2*(1-outgoing**2), f'tangent bound {tan_max}')
    # Initial position, tilted-face positions, following entry positions.
    check(Q(1,50)**2 < Q(1,48)**2*(1-Q(1,50)**2), 'source tangent below 1/48')
    check(Q(47,40)/Q(179,180) < Q(6,5), 'first face position')
    check(Q(6,5)+(15+Q(2,5))*Q(1,5) < Q(43,10), 'second entry position')
    check(Q(47,10)/Q(43,45) < 5, 'second face position')
    check(5+(15+Q(5,3))*Q(3,8) == Q(45,4), 'third entry position')
    check(Q(241,20)/Q(41,45) < Q(27,2), 'third face position')
    check((1-Q(1,3)**2)**3 > Q(4,5)**2, 'third gain ratio')
    check((1-Q(1,6)**2)**3 > Q(9,10)**2, 'second gain ratio')
    check(Q(13,10)**2-1 > (Q(13,10)-Q(47,100))**2, 'incidence factor below .47')
    E3 = -Q(10,13)*Q(3,2)+(50-Q(9,2))*Q(4,5)
    E2 = (2-Q(5,3)+35)*Q(9,10)
    check(E3 > 35 and E2 > 31, 'backward lever lower bounds')
    margins = [(2-Q(2,5)+31)*Q(19,20)-Q(6,5)*Q(47,100),
               (2-Q(5,3)+35)*Q(19,20)-5*Q(47,100),
               (50-Q(9,2))*Q(19,20)-Q(27,2)*Q(47,100)]
    check(min(margins) > 30, 'all monotonicity margins exceed 30')
    check(Q(4,5)/Q(49,45) > Q(7,10), 'position gains exceed .7')
    check(Q(19,20)**2*Q(3,10) > Q(1,4), 'angular slope derivative exceeds .25')
    check(Q(7,10)**2*Q(1,4)*30 > Q(1,2), 'entire family in C_2')

    # Common analytic cube for all native shape competitors.
    tiny = Q(31,100000)
    check(Q(423,1000)+9*tiny < Q(43,100), 'small-cube horizontal sine bound')
    check(1-tiny*tiny > Q(99,100)**2, 'small-cube w lower')
    check(Q(13,10)**2-Q(43,100)**2 > Q(6,5)**2, 'small-cube B lower')
    check(Q(43,100)+2*tiny < Q(1,2), 'small-cube tangential sine bound')
    check(1-Q(1,2)**2 > Q(17,20)**2, 'small-cube R stronger lower')
    check(Q(17,20)*Q(99,100)-Q(1,2)*tiny > Q(4,5), 'small-cube vertical lower')
    check(Q(6,5)*Q(99,100)-Q(43,100)*tiny > 1, 'small-cube face lower')
    check(1-Q(423,1000)**2 > Q(9,10)**2, 'small-cube source cosine')
    check(5+6*Q(423,1000)/Q(9,10) < 8, 'small-cube source position')
    small_position = Q(8)
    for distance in [15,15,200]:
        small_position=Q(5,2)*(small_position+3*Q(43,100))+distance*Q(43,80)
    check(small_position < 1000, 'small-cube position bound')
    check(5+36*Q(1,2)+9*Q(35,100) < 27, 'flat-state last offset')
    check(Q(13,10)**2 > Q(423,1000)+2*Q(423,1000)**2, 'flat algebraic degree regime')
    check(2*2 > Q(3)/Q(13,10), 'recursive order regime')

    # Graph count/degree/coefficient bounds for all six label matchings.
    max_degree = max_norm = max_count = 0
    for perm in permutations(range(3)):
        params, states, u, eqs, guards = graph_polynomials(perm)
        for expr in eqs+guards:
            degree, norm = integer_polynomial_info(expr)
            max_degree=max(max_degree,degree); max_norm=max(max_norm,norm)
        # Upper count: distinct copies for all permutations; input bounds,
        # output comparisons, separator and wedge-floor polynomials added.
        max_count=max(max_count,len(eqs)+len(guards))
    total_count=7*max_count+6+4*6+2+3+24
    check(max_degree <= 6, 'graph polynomial degree budget')
    check(max_norm < 2**50, 'graph polynomial norm budget')
    check(total_count < 4096, 'all-permutation sign polynomial count')
    check(2*(12+66)+3+1 == 160, 'quantified formula variable count')
    # The two coefficient-dependent families have norms a^2+1 and 2m+1.
    av,mv=sp.symbols('a m', positive=True)
    check(sp.expand((av+1)**2-(av**2+1)) == 2*av, 'wedge-floor coefficient norm factor')
    check(sp.expand(2*(mv+1)-(2*mv+1)) == 1, 'separation coefficient norm factor')

    # Three-dimensional adjugate and budget constants, as inequalities for q>=1.
    q, x = sp.symbols('q x', nonnegative=True)
    for label, expr in [('left null relation',64*q**3-6*q**2),
                        ('adjugate vector',64*q**3-36*q**3),
                        ('composed integer row',64*q**3-1-9*q**2),
                        ('composed error',256*q**3-3*q-1)]:
        coeffs=sp.Poly(sp.expand(expr.subs(q,x+1)),x).all_coeffs()
        check(all(c>=0 for c in coeffs) and any(c>0 for c in coeffs),label)
    check(Q(6,24)+Q(36,256)<1, 'candidate separation contradiction')
    check(Q(256,24)>4, 'candidate lines separated by more than 4r')
    check(Q(1,6)+Q(1,3)+Q(1,6)<=1, 'rotor error allocation')
    check(Q(1,4)+Q(1,8)+Q(1,8)+Q(1,4)+Q(1,4)==1, 'torus error allocation')
    check(Q(11000,343)<33, 'excluded speed volume fraction')
    check(Q(33,2*16**7)<Q(1,10**7), 'explicit speed exclusion below 1e-7')

    report=dict(status='EXACT_SUPPORTING_CHECKS_PASSED_NOT_LEAN_FORMALIZED',
                checks=checks, direction_endpoint_enclosures=endpoints,
                lower_monotonicity_margins=list(map(str,margins)),
                graph_variables=160, projection_steps=159,
                graph_max_degree=max_degree, graph_max_integer_norm=max_norm,
                sign_polynomial_count_upper=total_count,
                scope='Supporting inequalities and formal polynomial graph; analytic arguments and cited algebraic inverse theorems remain in the mathematical note.')
    destination=ROOT/'experiments/results/p3_broad_2026_09_29'
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'exact_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('checks','direction_endpoint_enclosures')}))


if __name__=='__main__':
    main()
