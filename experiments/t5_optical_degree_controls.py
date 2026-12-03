"""Exact optical-graph identities/degrees only; no optical evaluations/data."""
from fractions import Fraction as F
from pathlib import Path
from math import comb, factorial
import hashlib
import json

from regular_optical_bounds_control import Poly

Poly.size = 33


def degree(poly, indices=None):
    chosen = tuple(range(Poly.size)) if indices is None else tuple(indices)
    return max((sum(e[j] for j in chosen) for e in poly.terms), default=-1)


def derivative(poly, index):
    terms = {}
    for exponent, coefficient in poly.terms.items():
        if exponent[index]:
            new = list(exponent)
            new[index] -= 1
            terms[tuple(new)] = coefficient*exponent[index]
    return Poly(terms)


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def coefficient(l, r, R):
    return sum(choose(r, i)*choose(14+R, l-i)*choose(14+R+i, R+r)
               for i in range(min(r, l)+1))


def bound(l, r, R, K):
    multinomial = factorial(R+14)//(factorial(11)*factorial(R))
    return coefficient(l, r, R)*multinomial*(4*K)**3*8**11*10**R


def main():
    checks = []

    def check(name, condition, kind='rational'):
        checks.append({'name': name, 'kind': kind, 'passed': bool(condition)})

    def identity(name, poly):
        check(name, not poly.terms, 'polynomial')

    x0, z0 = Poly.var(0), Poly.var(1)
    ns = [Poly.var(j) for j in (2, 3, 4)]
    Bs = [Poly.var(j) for j in (5, 6, 7)]
    us = [Poly.var(j) for j in (8, 9, 10)]
    ts = [Poly.var(j) for j in (11, 12, 13)]
    source, gap, detector = [Poly.var(j) for j in (14, 15, 16)]
    Vs = [Poly.var(j) for j in (17, 18, 19)]
    Ws = [Poly.var(j) for j in (20, 21, 22)]
    xs = [x0, us[0], us[1]]
    auxiliary_indices = [1]+list(range(5, 14))
    other_physical = [0, 2, 3, 4]
    affine_indices = [14, 15, 16]
    transfer = []
    polynomial_degrees = []

    for i, (x, B, u, t, n, V, W) in enumerate(zip(xs, Bs, us, ts, ns, Vs, Ws)):
        Q2, d, C = 1+W*W, u-x, B-t
        sigma = B*t+x*u
        S, N = sigma-1, n*n-sigma
        glass, unit = B*B+x*x-n*n, u*u+t*t-1
        alignment = Q2*d*d-V*V*C*C
        Sraw = C*t-d*u
        Fpoly = Q2*d*t-V*V*C*u
        identity(f'layer {i+1} transmitted guard modulo unit relation', Sraw-S+unit)
        identity(f'layer {i+1} position denominator modulo glass relation', C*B-d*x-N-glass)
        identity(f'layer {i+1} normal-free Jacobian square identity',
                 Fpoly*Fpoly-V*V*Q2*Sraw*Sraw-(Q2*t*t-V*V*u*u)*alignment)
        det = derivative(glass, 5+i)*(derivative(unit, 8+i)*derivative(alignment, 11+i)
                                     -derivative(unit, 11+i)*derivative(alignment, 8+i))
        identity(f'layer {i+1} explicit auxiliary Jacobian determinant', det+8*B*Fpoly)
        identity(f'layer {i+1} saturated Jacobian identity modulo defining equations',
                 det*det-64*B*B*V*V*Q2*S*S
                 -64*B*B*((Q2*t*t-V*V*u*u)*alignment-V*V*Q2*unit*(Sraw+S)))
        identity(f'layer {i+1} gain replacement modulo physical invariants',
                 B*Sraw*N-B*S*(C*B-d*x)+B*unit*N+B*S*glass)
        a, b, c, denominator = B*S, x*S, u*N, t*N
        transfer.append((a, b, c, denominator))
        for label, polynomial, cap in [('glass', glass, 2), ('unit', unit, 2), ('alignment', alignment, 4)]:
            measured = degree(polynomial)
            polynomial_degrees.append({'layer': i+1, 'name': label, 'degree': measured})
            check(f'layer {i+1} {label} total degree bound', measured <= cap, 'degree')
            check(f'layer {i+1} {label} auxiliary degree at most two', degree(polynomial, auxiliary_indices) <= 2, 'degree')
        for label, polynomial in zip(('a', 'b', 'c', 'denominator'), transfer[-1]):
            check(f'layer {i+1} transfer {label} degree at most three', degree(polynomial) <= 3, 'degree')

    a1, b1, c1, d1 = transfer[0]
    a2, b2, c2, d2 = transfer[1]
    a3, b3, c3, d3 = transfer[2]
    K0 = a3*a2*a1
    L = d3*d2*d1
    Jb = a3*a2*b1+a3*b2*d1+b3*d2*d1
    Jg = a3*a2*c1+a3*c2*d1
    Jw = c3*d2*d1
    denominator = z0*L
    numerator = K0*(source*z0+6*x0)+3*z0*Jb+gap*z0*Jg+detector*z0*Jw
    nested_numerator = a3*(a2*(a1*(source*z0+6*x0)+(3*b1+gap*c1)*z0)
                             +(3*b2+gap*c2)*d1*z0)+(3*b3+detector*c3)*d2*d1*z0
    identity('full signed affine position composition', numerator-nested_numerator)
    check('observation numerator total degree eleven', degree(numerator) == 11, 'degree')
    check('observation denominator total degree ten', degree(denominator) == 10, 'degree')
    check('observation numerator auxiliary degree ten', degree(numerator, auxiliary_indices) == 10, 'degree')
    check('observation denominator auxiliary degree ten', degree(denominator, auxiliary_indices) == 10, 'degree')
    check('observation numerator nonlinear physical degree at most six', degree(numerator, other_physical) <= 6, 'degree')
    check('observation denominator nonlinear physical degree six', degree(denominator, other_physical) == 6, 'degree')
    check('observation remains affine in all geometry-source coordinates', degree(numerator, affine_indices) == 1 and degree(denominator, affine_indices) == 0, 'degree')
    check('observation numerator has no rotor component variables', degree(numerator, range(17, 23)) == 0, 'degree')
    check('observation denominator has no rotor component variables', degree(denominator, range(17, 23)) == 0, 'degree')
    check('shared beam and first-glass equations quadratic', degree(z0*z0+x0*x0-1) == 2 and degree(Bs[0]*Bs[0]+x0*x0-ns[0]*ns[0]) == 2, 'degree')

    h, wedge, phase = Poly.var(23), Poly.var(26), Poly.var(29)
    rotor_degrees = []
    for k in (0, 1, 2, 4):
        cosine = sum((comb(2*k, j)*(-1)**(j//2)*h**j for j in range(0, 2*k+1, 2)), Poly(0))
        sine = sum((comb(2*k, j)*(-1)**((j-1)//2)*h**j for j in range(1, 2*k+1, 2)), Poly(0))
        den = (1+phase*phase)*(1+h*h)**k
        av = wedge*((1-phase*phase)*cosine-2*phase*sine)
        aw = wedge*((1-phase*phase)*sine+2*phase*cosine)
        identity(f'exact rotor amplitude identity at symbolic index {k}', av*av+aw*aw-wedge*wedge*den*den)
        for stage, incoming in [('first', x0), ('later', us[0])]:
            cleared = (den*den+aw*aw)*(us[1]-incoming)**2-av*av*(Bs[1]-ts[1])**2
            hd = degree(cleared, [23])
            yd = degree(cleared, [0, 26, 29])
            zd = degree(cleared, auxiliary_indices)
            rotor_degrees.append({'k': k, 'stage': stage, 'speed_degree': hd, 'other_degree': yd, 'aux_degree': zd})
            check(f'{stage} rotor alignment speed degree at index {k}', hd <= 4*k, 'degree')
            check(f'{stage} rotor alignment nonspeed degree at index {k}', yd <= (8 if stage == 'first' else 6), 'degree')
            check(f'{stage} rotor alignment auxiliary degree at index {k}', zd <= 2, 'degree')

    check('first-exit S lower margin', F(24, 85)*F(1, 5) == F(24, 425) > 0)
    check('position denominator index margin', F(13, 10)*(F(13, 10)-1) == F(39, 100) > 0)
    check('beam sine bound follows from native25 and pi upper', F(25, 180)*F(22, 7) < F(1, 2))
    check('beam vertical exceeds four fifths', 1-F(1, 2)**2 > F(4, 5)**2)
    check('native one-thousandth-degree shift retains radians conversion', F(1, 1000)/180 == F(1, 180000))
    for b in range(1, 19):
        for axis_count in range(1, min(2, b)+1):
            R = 8*b+2*axis_count
            check(f'shared-state ledger b{b} a{axis_count}', R == 9*b+axis_count-(b-axis_count), 'count')
            check(f'shared-state upper bound b{b} a{axis_count}', R <= 148, 'count')
    check('one-block auxiliary tradeoff acknowledged', 8+2 == 10 > 9)
    check('prefix-only block needs five local coordinates', len(['u1', 't1', 'B2', 'u2', 't2']) == 5)
    check('ordinary maximum kernel variable count', 18+2*148+18+1 == 333)
    check('center maximum kernel variable count', 19+2*148+19+1 == 335)
    check('base potentially active row count at four hundred scalars', 4*400+36 == 1636)
    check('uniform-group degree constants at K199', 4*199 == 796 and 8 < 196 and 10 < 28)
    for l in (4, 5):
        r = 14+l
        R = 148
        check(f'maximal support coefficient l{l}', coefficient(l, r, R) == comb(r, l), 'count')
    Kindex = 199
    support_sums = {}
    for l, row_count in ((4, 1636), (5, 1674)):
        total = 0
        for r in range(l, 14+l+1):
            blocks = r if l == 4 else r-1
            R = 8*blocks+4
            total += comb(row_count, r)*bound(l, r, R, Kindex)
        support_sums[str(l)] = {'rows': row_count, 'exact_bound': str(total), 'decimal_digits': len(str(total))}
        check(f'candidate bound remains enormous l{l}', total > 10**100, 'count')

    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        root/'paper/T5_OPTICAL_DEGREE_REDUCTION_2026_09_17.md',
        root/'experiments/regular_optical_bounds_control.py',
        root/'paper/EXPLICIT_OPTICAL_RELATION.md',
        root/'paper/PRISM_ELIMINATION.md',
        root/'paper/ATTACK_PRIOR_MARGINS_2026_09_17.md',
        root/'paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md',
        root/'paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md',
        root/'paper/T5_MINIMAX_ATTACK_2026_09_17.md',
    ]
    report = {
        'passed': all(c['passed'] for c in checks),
        'scope': 'Exact formal polynomial identities, degree expansions, rotor substitution controls, rational margins and integer candidate-bound counts only. No optical evaluations, inverse decisions, observation/archive inputs.',
        'completion_verdict': 'T5 remains open. Smaller complete theoretical kernel; useful computation unproved.',
        'check_count': len(checks),
        'polynomial_identity_count': sum(c['kind'] == 'polynomial' for c in checks),
        'checks': checks,
        'instantaneous_equation_degrees': polynomial_degrees,
        'rotor_degree_checks': rotor_degrees,
        'observation_degrees': {
            'numerator_total': degree(numerator), 'denominator_total': degree(denominator),
            'numerator_auxiliary': degree(numerator, auxiliary_indices),
            'denominator_auxiliary': degree(denominator, auxiliary_indices),
            'numerator_other_nonlinear': degree(numerator, other_physical),
            'denominator_other_nonlinear': degree(denominator, other_physical),
            'numerator_terms': len(numerator.terms), 'denominator_terms': len(denominator.terms),
        },
        'support_upper_sums_at_K199_m400': support_sums,
        'source_sha256': {str(s.relative_to(root)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }
    out = root/'experiments/results/t5_optical_degree_2026_09_17/optical_degree_controls.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    print(json.dumps({'passed': report['passed'], 'check_count': len(checks),
                      'polynomial_identity_count': report['polynomial_identity_count'],
                      'candidate_bound_digits': {k: v['decimal_digits'] for k, v in support_sums.items()},
                      'report': str(out)}, indent=2))
    if not report['passed']:
        raise AssertionError([c['name'] for c in checks if not c['passed']])


if __name__ == '__main__':
    main()
