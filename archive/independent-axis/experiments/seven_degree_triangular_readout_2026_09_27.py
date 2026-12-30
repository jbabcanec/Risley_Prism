"""Analytic rotor identities and generic monotone scalar controls only.

No optical map, expression, record, state or numerical enclosure is imported
or evaluated. Generic scalar targets below are not optical observations.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def generic_clipped_bisection(oracle, target, interval, steps):
    """Free monotone interval-oracle algorithm; never called on optics."""
    lo, hi = map(F, interval)
    history = []
    for _ in range(steps):
        mid = (lo+hi)/2
        flo, fhi = oracle(mid)
        if target < flo:
            hi = mid
            history.append('left')
        elif target > fhi:
            lo = mid
            history.append('right')
        else:
            history.append('ambiguous')
            return mid, history
    return (lo+hi)/2, history


def main():
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def zero(name, expression):
        check(name, sp.simplify(expression) == 0)

    frequencies = (sp.Rational(5, 8), sp.Rational(5, 4), sp.Rational(5, 2))
    r = sp.sqrt(2)/2
    h, q = sp.sqrt(2-sp.sqrt(2))/2, sp.sqrt(2+sp.sqrt(2))/2
    expected = {0: (0, 0, 0), 8: (1, 0, 0), 4: (r, 1, 0), 2: (h, r, 1)}
    for k, row in expected.items():
        for j in range(3):
            zero(f'exact Y rotor row {k} component {j+1}', sp.sin(2*sp.pi*frequencies[j]*sp.Rational(k, 20))-row[j])
    for j, value in enumerate((q, r, 0)):
        zero(f'exact X row2 component {j+1}', sp.cos(2*sp.pi*frequencies[j]*sp.Rational(2, 20))-value)
    check('sqrt2 over2 upper rational bound', F(1, 2) < F(3, 4)**2)
    check('sin pi8 upper rational bound by squaring positive radicals', F(34, 25)**2 < 2)
    zero('sin pi8 bound equivalent radical threshold', 2-4*sp.Rational(2, 5)**2-sp.Rational(34, 25))
    check('native wedge-sine cosine floor', 1-F(1, 8)**2 > F(99, 100)**2)

    # Free triangular derivative structure, not an optical derivative evaluation.
    m1, m2, m3, gx = sp.symbols('m1 m2 m3 gx', positive=True)
    j21, j31, j32, j51, j52, gy1, gy2, gy3 = sp.symbols('j21 j31 j32 j51 j52 gy1 gy2 gy3')
    matrix = sp.Matrix([[1, 0, 0, 0, 0],
                        [gy1, m1, 0, 0, 0],
                        [gy2, j21, m2, 0, 0],
                        [gy3, j31, j32, m3, 0],
                        [0, j51, j52, 0, gx]])
    zero('free five-readout determinant', matrix.det()-m1*m2*m3*gx)
    check('X row2 has no final wedge or Y-source derivative', matrix[4, 0] == 0 and matrix[4, 3] == 0)

    # No zero-wedge optical substitution: only a free additive recurrence.
    p, t, gap, distance = sp.symbols('p t gap distance')
    glass = sp.symbols('glass1:4')
    position = p+6*t
    for leg, air in zip(glass, (gap, gap, distance)):
        position = position+leg+air*t
    zero('full flat offset includes final distance', position-p-((6+2*gap+distance)*t+sum(glass)))

    # Exact scalar convexity identity proves the lower slope for a free cubic.
    x, y = sp.symbols('x y', real=True)
    zero('generic cubic secant factorization', (y+y**3)-(x+x**3)-(y-x)*(1+x*x+x*y+y*y))
    zero('generic secant nonnegative excess as sum of squares', x*x+x*y+y*y-((x+y/2)**2+3*y*y/4))
    histories = set()
    generic_cases = (F(-2), F(-1), F(-2, 7), F(0), F(3, 8), F(1), F(2))
    for nu in (F(0), F(1, 1024)):
        for case in generic_cases:
            function = lambda value: value+value**3
            target = function(case)
            truth = min(F(1), max(F(-1), case))
            widths = []

            def oracle(value):
                answer = function(value)
                enclosure = (answer-nu/4, answer+3*nu/4)
                widths.append(enclosure[1]-enclosure[0])
                return enclosure

            steps = 12
            estimate, history = generic_clipped_bisection(oracle, target, (-1, 1), steps)
            histories.update(history)
            bound = max(F(1, 2**steps), nu)  # lower derivative m=1
            check(f'generic clipped cubic error case {case}, width {nu}', abs(estimate-truth) <= bound)
            check(f'generic query budget case {case}, width {nu}', len(widths) == len(history) <= steps)
            check(f'generic certified widths case {case}, width {nu}', all(width <= nu for width in widths))
            check(f'generic native interval retention case {case}, width {nu}', -1 <= estimate <= 1)
    check('generic both strict sign branches and ambiguity exercised', histories == {'left', 'right', 'ambiguous'})

    # An earlier-coordinate perturbation can remove the next exact root.
    # This example is an abstract affine function, not a physical record.
    target, shift, truth = F(1), F(-1, 4), F(1)
    estimate, history = generic_clipped_bisection(lambda v: (v+shift, v+shift), target, (-1, 1), 10)
    check('generic inconsistent next-stage target is clipped', estimate <= 1 and abs(estimate-truth) <= F(1, 2**10))
    check('generic clipping retains shifted-target stability bound', abs(estimate-truth) <= abs(shift)+F(1, 2**10))
    check('out-of-image generic target uses full-interval bisection without endpoints', history == ['right']*10)

    c1 = F(1)
    c2 = 1+F(400, 3)*49*F(3, 4)*c1
    c3 = 1+F(400, 3)*(49*F(2, 5)*c1+44*F(3, 4)*c2)
    check('second wedge error multiplier', c2 == 4901)
    check('third wedge error multiplier', c3 == F(64701043, 3))
    angular = F(2000, 33)
    check('angle conversion uses pi>3 and cosine>99/100', angular == F(180, 3)/F(99, 100))
    px = F(1600, 3)*(49+33*c2)
    check('X-source bound eliminates third wedge', px == F(258851200, 3))
    J = 38
    b = F(1, 8*2**J)
    for i, coefficient in enumerate((c1, c2, c3)):
        check(f'J38 ideal wedge {i+1} error below .001degree', angular*coefficient*b < F(1, 1000))
    check('J38 ideal X-source error below .001', px*b < F(1, 1000))
    check('J38 scalar query budget', 3*J == 114)

    epsilon = F(1, 2**60)
    Jfinite = 40
    w = F(1, 8*2**Jfinite)+F(2035, 192)*epsilon
    check('native minimum scalar slope', F(3, 400)*50 == F(3, 8))
    check('source-error propagation scalar factor', F(1331, 512)/F(3, 8) == F(1331, 192))
    check('query-width plus source-error propagation', F(8, 3)+F(1331, 192) == F(1843, 192))
    check('query width, returned-point rounding and source propagation', F(8, 3)+1+F(1331, 192) == F(2035, 192))
    for i, coefficient in enumerate((c1, c2, c3)):
        check(f'J40 finite arithmetic wedge {i+1} including angle rounding below .001degree', angular*coefficient*w+epsilon < F(1, 1000))
    check('J40 finite arithmetic X-source below .001', epsilon+px*w < F(1, 1000))
    check('J40 finite arithmetic Y-source below .001', epsilon < F(1, 1000))
    check('J40 scalar query budget', 3*Jfinite == 120)
    check('J40 finite arithmetic budget stays below noiseless J38 budget', w < b)

    paths = [
        'paper/SEVEN_DEGREE_TRIANGULAR_READOUT_2026_09_27.md',
        'experiments/seven_degree_triangular_readout_2026_09_27.py',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'reverse_problem_v2/core.py',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Exact rotor identities and free monotone-function controls; no optical evaluation or recovery.',
        'optical_states': 0, 'optical_records': 0, 'optical_expression_evaluations': 0,
        'optical_derivative_boxes': 0, 'optical_forward_calls': 0,
        'optical_inverse_iterations': 0,
        'nominal_rotors': ['5/8', '5/4', '5/2'], 'nominal_phases': [0, 0, 0],
        'exact_grid': 't_k=k/20', 'y_indices_in_solution_order': [0, 8, 4, 2], 'x_index': 2,
        'unknown_coordinates': ['A1', 'A2', 'A3', 'pX', 'pY'], 'supplied_coordinate_count': 13,
        'wedge_sine_error_multipliers': [str(c1), str(c2), str(c3)],
        'ideal_halvings': J, 'ideal_scalar_query_cap': 3*J,
        'finite_arithmetic_halvings': Jfinite, 'finite_arithmetic_scalar_query_cap': 3*Jfinite,
        'finite_arithmetic_width_and_source_error': str(epsilon),
        'returned_sine_rounding_bound': str(epsilon), 'degree_conversion_rounding_bound': str(epsilon),
        'finite_arithmetic_common_error_coefficient': '2035/192',
        'nominal_constructive_algorithm_theorem': True,
        'optical_algorithm_executed': False, 'neighboring_rotor_box_algorithm_proved': False,
        'blind_full18_recovery_proved': False,
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    destination = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_triangular_readout.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'report': str(destination)}))


if __name__ == '__main__':
    main()
