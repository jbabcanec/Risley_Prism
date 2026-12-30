"""Exact symbolic/scalar controls; no optics or observation inputs."""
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

    x, s, c, B, h, chi, p, m, g, q, A, G = [Poly.var(i) for i in range(12)]
    identity('glass radicand unchanged by reflection', (-x)**2-x*x)
    identity('normal cosine radicand unchanged by reflection', (-s)**2-s*s)
    identity('h reverses under simultaneous incoming and normal reflection', c*(-x)+(-s)*B+(c*x+s*B))
    identity('exit radicand unchanged by reflection', (-h)**2-h*h)
    identity('outgoing lateral component reverses', c*(-h)-(-s)*chi+(c*h-s*chi))
    identity('outgoing vertical component unchanged', (-s)*(-h)+c*chi-(s*h+c*chi))
    identity('intersection denominator unchanged', (1-(-m)*(-g))-(1-m*g))
    identity('gain numerator unchanged', (1-(-m)*(-q))-(1-m*q))
    identity('signed position recurrence reverses', A*((-p)+3*(-g))+G*(-q)+(A*(p+3*g)+G*q))

    M, harmonics, residue = 20, (1, 1, -3), 1
    speeds = tuple(F(20*v, M) for v in harmonics)
    check('native physical speed order', speeds == (F(1), F(1), F(-3)))
    check('all speeds nonzero', all(v != 0 for v in speeds))
    check('all speeds strictly inside original prior', all(abs(v) < F(7, 2) for v in speeds))
    check('exactly two distinct speeds and two magnitudes', len(set(speeds)) == 2 and len(set(map(abs, speeds))) == 2)
    check('cycle count divisible by four', M % 4 == 0)
    for j, v in enumerate(harmonics):
        check(f'prism {j+1} common signed odd residue', (v-residue) % 4 == 0, 'congruence')
        check(f'prism {j+1} quadrature shift modulo integer cycles', (F(-residue*v, 4)+F(1, 4)).denominator == 1, 'congruence')
        check(f'prism {j+1} half-cycle sign reversal', (F(v, 2)-F(1, 2)).denominator == 1, 'congruence')
        check(f'prism {j+1} full-cycle return', F(v).denominator == 1, 'congruence')
    formal_configurations = {
        tuple(F(v*k, M) % 1 for v in harmonics) for k in range(M)
    }
    check('twenty distinct formal joint rotor configurations', len(formal_configurations) == 20, 'congruence')

    def row_at(k, axis):
        # A row of the formal replication operator, not an optical sample.
        index = (k if axis == 0 else k-residue*(M//4)) % M
        return (index % (M//2), 1 if index < M//2 else -1)

    rows = [row_at(k, axis) for k in range(200) for axis in (0, 1)]
    check('formal 200-point two-axis operator has 400 rows', len(rows) == 400, 'formal-replication')
    check('each formal row is a signed basis coordinate', all(0 <= j < 10 and sign in (-1, 1) for j, sign in rows), 'formal-replication')
    check('first ten horizontal rows form identity minor', [row_at(k, 0) for k in range(10)] == [(k, 1) for k in range(10)], 'formal-replication')
    check('formal operator rank is exactly ten via identity minor and ten columns', len({j for j, sign in rows}) == 10, 'formal-replication')
    check('formal quarter-cycle relation for all retained indices', all(row_at(k, 1) == row_at(k-5, 0) for k in range(200)), 'formal-replication')
    check('formal half-cycle output reflection for all retained indices', all(row_at(k+10, axis) == (row_at(k, axis)[0], -row_at(k, axis)[1]) for k in range(200) for axis in (0, 1)), 'formal-replication')
    check('formal full-cycle output replication for all retained indices', all(row_at(k+20, axis) == row_at(k, axis) for k in range(200) for axis in (0, 1)), 'formal-replication')

    epsilon = F(1, 100)
    varying_indices = tuple(range(3, 14))
    check('eleven original coordinates vary', len(varying_indices) == 11)
    check('speed and beam-source coordinates do not vary', set(varying_indices).isdisjoint({0, 1, 2, 14, 15, 16, 17}))
    check('Borsuk sphere dimension matches compressed target', len(varying_indices)-1 == M//2 == 10)
    check('native antipodal separation and estimator floor', 2*epsilon == F(1, 50) and epsilon > F(1, 1000))
    check('wedge cube positive and inside prior', 0 < 1-epsilon < 1+epsilon < 18)
    check('phase cube inside prior', epsilon < 18)
    check('index cube strictly inside original interval', F(13, 10) < F(3, 2)-epsilon < F(3, 2)+epsilon < F(9, 5))
    check('geometry cube strictly inside original interval', 50 < 100-epsilon < 100+epsilon < 200 and 2 < 6-epsilon < 6+epsilon < 15)

    # The initial pi>3 lower bound was too weak for the strict 1/60 normal
    # estimate. Its failing report and exact source are preserved separately.
    pi_lo, pi_hi = F(31, 10), F(22, 7)
    alpha_max = (1+epsilon)*pi_hi/180
    alpha_min = (1-epsilon)*pi_lo/180
    phase_max = epsilon*pi_hi/180
    check('wedge radian upper below one fiftieth', alpha_max < F(1, 50))
    sine_alpha_lower = alpha_min-alpha_max**3/6
    cos_phase_lower = 1-phase_max**2/2
    normal_lower = sine_alpha_lower*cos_phase_lower
    check('zero-time wedge sine lower positive', sine_alpha_lower > 0)
    check('zero-time phase cosine lower positive', cos_phase_lower > 0)
    check('zero-time projected normal lower above one sixtieth', normal_lower > F(1, 60))

    s_cap, nlo, nhi = F(1, 50), F(149, 100), F(151, 100)
    direction_cap = 3*nhi*s_cap
    check('three-stage incoming and h induction bound', direction_cap == F(453, 5000) < F(1, 10))
    check('exit-root strict lower ninety-nine hundredths', 1-F(1, 10)**2 > F(99, 100)**2)
    check('normal-cosine strict lower ninety-nine hundredths', 1-s_cap*s_cap > F(99, 100)**2)
    vertical_lower = F(99, 100)**2-s_cap*F(1, 10)
    check('outgoing vertical bound exact', vertical_lower == F(9781, 10000))
    check('outgoing vertical above nineteen twentieths', vertical_lower > F(19, 20))
    check('glass root greater than one', nlo*nlo-F(1, 10)**2 > 1)
    check('air slope below one ninth', F(1, 10)/F(19, 20) < F(1, 9))
    check('normal slope below one fortieth', s_cap/F(99, 100) < F(1, 40))
    intersection_lower = 1-F(1, 40)*F(1, 10)
    check('intersection margin exact', intersection_lower == F(399, 400) > 0)
    gain_upper = (1+F(1, 40)*F(1, 9))/intersection_lower
    check('gain below one hundred one hundredths', gain_upper < F(101, 100))
    a_cap, g_cap, q_cap, gap_cap, d_cap = F(101, 100), F(1, 10), F(1, 9), F(601, 100), F(10001, 100)
    first_position_bound = a_cap*3*g_cap+gap_cap*q_cap
    second_position_bound = a_cap*(1+3*g_cap)+gap_cap*q_cap
    output_bound = a_cap*(2+3*g_cap)+d_cap*q_cap
    check('first downstream entry magnitude below one', first_position_bound < 1)
    check('second downstream entry magnitude below two', second_position_bound < 2)
    check('both outputs all-time magnitude below fourteen', output_bound < 14)
    momentum_lower = 3*F(49, 100)*F(1, 60)
    output_lower = F(9999, 100)*momentum_lower
    check('zero-time horizontal momentum strict lower', momentum_lower == F(49, 2000))
    check('zero-time output strict lower exact', output_lower == F(489951, 200000))
    check('zero-time output exceeds two', output_lower > 2)
    check('moderate output class retained with large strict slack', output_bound < 14 < 50)

    sensitivity = (1352, 1208, 1043)
    time_lipschitz = 2*pi_hi*s_cap*sum(v*abs(n) for v, n in zip(sensitivity, speeds))
    check('normal sensitivity weighted by actual speed magnitudes', sum(v*abs(n) for v, n in zip(sensitivity, speeds)) == 5689)
    check('all-time Lipschitz coefficient exact', time_lipschitz == F(125158, 175))
    check('all-time Lipschitz coefficient below seven hundred sixteen', time_lipschitz < 716)
    allowed_harmonics = {}
    for cycle in (4, 8, 12, 16, 20):
        allowed = [v for v in range(-20, 21) if (v-1) % 4 == 0 and abs(F(20*v, cycle)) <= F(7, 2)]
        allowed_harmonics[str(cycle)] = allowed
        check(f'at most two distinct allowed harmonics at cycle {cycle}', len(allowed) <= 2, 'congruence')
    check('M20 allowed harmonics exactly minus three and one', allowed_harmonics['20'] == [-3, 1], 'congruence')

    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        root/'paper/T5_OPTICAL_CLOSURE_ATTACK_2026_09_17.md',
        root/'experiments/regular_optical_bounds_control.py',
        root/'paper/ATTACK_FINITE_DATA_2026_09_17.md',
        root/'paper/OUTSIDE_OBSERVABILITY_2026_09_17.md',
        root/'paper/REGULAR_SIGNED_CONE_2026_09_17.md',
        root/'paper/RAY_TRANSFER_ELIMINATION.md',
        root/'risley_lattice/fmodel.py',
    ]
    report = {
        'passed': all(c['passed'] for c in checks),
        'scope': 'Exact polynomial, rational, rotor-congruence and formal signed-replication controls only. No optical imports/evaluations, inverse decisions, observation inputs or archive reads.',
        'completion_verdict': 'T5 remains open. New exact regular-family ambiguity, not complete confinement.',
        'check_count': len(checks),
        'polynomial_identity_count': sum(c['kind'] == 'polynomial' for c in checks),
        'checks': checks,
        'constants': {
            'speed_order': [str(v) for v in speeds],
            'native_cube_halfwidth': str(epsilon),
            'native_cube_dimension': len(varying_indices),
            'formal_joint_rotor_configurations': len(formal_configurations),
            'formal_replication_rank': 10,
            'direction_h_cap': str(direction_cap),
            'vertical_strict_lower': str(vertical_lower),
            'gain_strict_upper': str(gain_upper),
            'first_position_strict_upper': str(first_position_bound),
            'second_position_strict_upper': str(second_position_bound),
            'output_magnitude_strict_upper': str(output_bound),
            'zero_time_output_strict_lower': str(output_lower),
            'time_lipschitz_upper': str(time_lipschitz),
            'allowed_harmonics': allowed_harmonics,
        },
        'source_sha256': {str(s.relative_to(root)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }
    out = root/'experiments/results/t5_optical_closure_2026_09_17/optical_closure_controls_corrected.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    print(json.dumps({'passed': report['passed'], 'check_count': len(checks), 'polynomial_identity_count': report['polynomial_identity_count'], 'report': str(out)}, indent=2))
    if not report['passed']:
        raise AssertionError([c['name'] for c in checks if not c['passed']])


if __name__ == '__main__':
    main()
