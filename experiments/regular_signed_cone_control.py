"""Exact cone-separator controls; no optical model calls or observation inputs."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

from regular_optical_bounds_control import Poly


def main():
    checks = []

    def check(name, condition, kind='rational'):
        checks.append({'name': name, 'kind': kind, 'passed': bool(condition)})

    def identity(name, polynomial):
        check(name, not polynomial.terms, 'polynomial')

    a1, a2, a3, p1, g1, g2, g3, q1, q2, q3, gap, G = [Poly.var(i) for i in range(12)]
    p2 = a1*(p1+3*g1)+gap*q1
    p3 = a2*(p2+3*g2)+gap*q2
    output = a3*(p3+3*g3)+G*q3
    K = a3*a2*a1
    H = K*g1+a3*a2*g2+a3*g3
    J = a3*a2*q1+a3*q2
    identity('exact positive-coefficient three-prism transfer expansion',
             output-K*p1-3*H-gap*J-G*q3)
    identity('source floor for arbitrary source sign and 0<=K<=1',
             K*p1+5-K*(p1+5)-5*(1-K))
    n, D, chi, V, M, m, q, g = [Poly.var(i) for i in range(8)]
    identity('deflection lower bound modulo root invariant',
             (D-chi-(n-1))*(D+chi)-(n-1)*(n+1-D-chi)
             -(D*D-chi*chi-n*n+1))
    identity('gain at most one numerator difference',
             (1-m*g)-(1-m*q)-m*(q-g))
    identity('division-free physical-coordinate inequality',
             (2500+(M+5)**2)*V**2-(M+5)**2
             -2500*V**2+(M+5)**2*(1-V**2))

    nmin, nu = F(13, 10), F(181, 100)
    rlo, rhi = F(3, 25), F(1, 8)
    check('glass lower index increment', nmin-1 == F(3, 10) > 0)
    check('positive source-prior radius', F(5) > 0)
    check('positive original lower workpiece distance', F(50) > 0)
    check('positive ordinary wedge interval', 0 < rlo < rhi < F(1, 3))
    check('wedge interval inside actual 18-degree upper prior via tan theta>=theta and pi>3',
          rhi < F(3, 10))
    check('r over 1+r squared increases on chosen interval', 1-rhi*rhi > 0)
    sin_wedge_lower = rlo/(1+rlo*rlo)
    check('rational wedge sine lower bound', sin_wedge_lower == F(75, 634))
    phase_rad_upper = F(22, 7)/10
    check('original phase radian upper bound', phase_rad_upper == F(11, 35))
    cos_phase_lower = 1-phase_rad_upper**2/2
    check('cosine quadratic lower bound exact', cos_phase_lower == F(2329, 2450))
    check('original phase cosine greater than 19/20', cos_phase_lower > F(19, 20))
    projected_normal_lower = sin_wedge_lower*F(19, 20)
    check('projected normal lower bound', projected_normal_lower == F(285, 2536))
    check('projected normal greater than 1/9', projected_normal_lower > F(1, 9))
    V_lower = 3*(nmin-1)*projected_normal_lower
    check('cone physical expression greater than 1/10', V_lower > F(1, 10))
    check('slope at momentum 1/10 squared', F(1, 10)**2/(1-F(1, 10)**2) == F(1, 99))
    check('output bound 50/sqrt99-5 greater than 1/40', F(2500, 99) > F(201, 40)**2)
    check('strict rational squared slack for output floor', F(2500, 99)-F(201, 40)**2 == F(301, 158400))
    h_upper = F(1, 100)+3*nu*rhi
    check('all-time induction direction upper bound', h_upper == F(551, 800))
    check('all-time induction h below 7/10', h_upper < F(7, 10))
    check('all-time transmitted root above 7/10', 1-F(7, 10)**2 > F(7, 10)**2)
    t_lower = F(7, 10)*(F(16, 17)-rhi)
    check('all-time outgoing vertical lower bound', t_lower == F(777, 1360))
    check('all-time outgoing vertical greater than 1/2', t_lower > F(1, 2))
    check('all-time intersection lower bound', 1-rhi*F(5, 4) == F(27, 32) > 0)
    check('normal cosine conservative original bound', F(9, 10) > F(16, 17)**2)
    check('per-stage absolute direction increment bound uses index upper exceeding one', nu > 1)
    beam_sine_lower = F(5, 12)-F(55, 126)**3/6
    check('chosen beam interval lies inside actual 25-degree native prior', beam_sine_lower > F(1, 100))
    check('normal positive cone source bound at lower gain endpoint', 0*F(-5) >= -5)
    check('normal positive cone source bound at upper gain endpoint', 1*F(-5) == -5)

    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        root/'paper/REGULAR_SIGNED_CONE_2026_09_17.md',
        root/'experiments/regular_optical_bounds_control.py',
        root/'paper/RAY_TRANSFER_ELIMINATION.md',
        root/'paper/ATTACK_PRIOR_MARGINS_2026_09_17.md',
    ]
    report = {
        'passed': all(c['passed'] for c in checks),
        'scope': 'Exact scalar and polynomial cone controls only; no optical model imports/evaluations, inverse decisions, observation input or archive reads.',
        'check_count': len(checks),
        'polynomial_identity_count': sum(c['kind'] == 'polynomial' for c in checks),
        'checks': checks,
        'constants': {
            'wedge_tangent_interval': [str(rlo), str(rhi)],
            'beam_horizontal_cap': str(F(1, 100)),
            'projected_normal_strict_lower': str(projected_normal_lower),
            'physical_expression_strict_lower': str(V_lower),
            'zero_time_output_strict_lower': str(F(1, 40)),
            'all_time_direction_cap': str(h_upper),
            'all_time_vertical_strict_lower': str(t_lower),
        },
        'source_sha256': {str(s.relative_to(root)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }
    out = root/'experiments/results/regular_signed_cone_2026_09_17/regular_signed_cone_control.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    print(json.dumps({'passed': report['passed'], 'check_count': len(checks), 'polynomial_identity_count': report['polynomial_identity_count'], 'report': str(out)}, indent=2))
    if not report['passed']:
        raise AssertionError([c['name'] for c in checks if not c['passed']])


if __name__ == '__main__':
    main()
