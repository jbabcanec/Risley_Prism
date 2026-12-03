"""Exact scalar/finite-field/synthetic rotor controls; no optical evaluation."""
from fractions import Fraction as F
from pathlib import Path
from functools import reduce
from math import gcd
import hashlib
import json

from regular_optical_bounds_control import Poly


def remainder(dividend, divisor, prime):
    result = [v % prime for v in dividend]
    while result and not result[-1]:
        result.pop()
    while len(result) >= len(divisor):
        multiplier = result[-1]*pow(divisor[-1], -1, prime) % prime
        shift = len(result)-len(divisor)
        for i, coefficient in enumerate(divisor):
            result[shift+i] = (result[shift+i]-multiplier*coefficient) % prime
        while result and not result[-1]:
            result.pop()
    return result


def cmul(a, b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])


def norm_squared(a):
    return a[0]*a[0]+a[1]*a[1]


def inside(point, rectangle):
    return all(lo <= value <= hi for value, (lo, hi) in zip(point, rectangle))


def main():
    checks = []

    def check(name, condition, kind='rational'):
        checks.append({'name': name, 'kind': kind, 'passed': bool(condition)})

    m = Poly.var(0)
    W, L = Poly(-1), 50-m
    polynomial = 4*((W+m*L)**2-(F(3, 2)*m)**2*(L*L+W*W))
    coefficients = [4, -400, -12501, 500, -5]
    expected = sum((coefficient*m**degree for degree, coefficient in enumerate(coefficients)), Poly(0))
    check('exact formal quartic coefficient specialization', not (polynomial-expected).terms, 'polynomial')
    check('rational quartic is primitive', reduce(gcd, map(abs, coefficients)) == 1)
    prime = 7
    check('finite field modulus is prime', all(prime % i for i in range(2, prime)))
    check('leading coefficient preserves quartic degree modulo seven', coefficients[-1] % prime != 0)
    normalized = [(v*pow(coefficients[-1], -1, prime)) % prime for v in coefficients]
    check('monic modulo-seven coefficients', normalized == [2, 3, 4, 5, 1])
    linear_values = {}
    for root in range(prime):
        value = sum(v*pow(root, k, prime) for k, v in enumerate(normalized)) % prime
        linear_values[str(root)] = value
        check('no linear root modulo seven at '+str(root), value != 0, 'finite-field')
    quadratic_remainders = {}
    for constant in range(prime):
        for linear in range(prime):
            rem = remainder(normalized, [constant, linear, 1], prime)
            quadratic_remainders[f'{constant},{linear}'] = rem
            check(f'no monic quadratic divisor modulo seven {constant},{linear}', bool(rem), 'finite-field')
    check('all monic quadratic divisors tested', len(quadratic_remainders) == prime**2)

    # Exact synthetic normals, not optical observations or physical trajectories.
    rotation = (F(3, 5), F(4, 5))
    z0 = (F(3, 20), F(0))
    z1 = (F(9, 100), F(3, 25))
    check('synthetic rotation lies on unit circle', norm_squared(rotation) == 1, 'synthetic-rotor')
    check('synthetic first transition', cmul(rotation, z0) == z1, 'synthetic-rotor')
    check('synthetic first pair has equal amplitude', norm_squared(z0) == norm_squared(z1), 'synthetic-rotor')
    quotient_numerator = cmul(z1, (z0[0], -z0[1]))
    quotient = tuple(v/norm_squared(z0) for v in quotient_numerator)
    check('nonzero first pair reconstructs rotation exactly', quotient == rotation, 'synthetic-rotor')
    check('synthetic rotation principal angle below pi/3', rotation[0] > F(1, 2) and rotation[1] > 0)
    check('pi/3 lies within speed one-step phase cap', F(1, 3) < F(7, 20))
    check('original speed one-step phase lies inside principal branch', 2*F(7, 2)*F(1, 20) == F(7, 20) < 1)
    check('constant magnitude does not establish third-sample recurrence',
          norm_squared(z0) == norm_squared(z1) and cmul(rotation, z1) != z0, 'synthetic-rotor')
    check('zero normal stays zero under arbitrary rotation', cmul(rotation, (F(0), F(0))) == (0, 0), 'synthetic-rotor')
    check('zero first normal cannot produce nonzero next normal', cmul(rotation, (F(0), F(0))) != z1, 'synthetic-rotor')
    check('signed amplitude has two opposite prior sectors', z0[0] > 0 and (-z0[0]) < 0 and z0[1] == 0)
    sine18_lower = F(3, 10)-F(11, 35)**3/6
    check('synthetic amplitude inside original sine-amplitude disk', sine18_lower > z0[0])
    rect0 = ((F(14, 100), F(16, 100)), (F(-1, 100), F(1, 100)))
    rect1 = ((F(8, 100), F(10, 100)), (F(11, 100), F(13, 100)))
    check('synthetic common normal satisfies both rotated rectangles',
          inside(z0, rect0) and inside(cmul(rotation, z0), rect1), 'synthetic-rotor')
    wrong = (F(16, 100), F(1, 100))
    check('independent first-rectangle choice can violate shared rotation',
          inside(wrong, rect0) and not inside(cmul(rotation, wrong), rect1), 'synthetic-rotor')
    check('zero-wedge branch excluded when a rectangle omits origin', not inside((0, 0), rect0), 'synthetic-rotor')

    # A positive-derivative toy map f(m)=m on [0,1] demonstrates clipping.
    center, allowance = F(3, 2), F(1)
    clipped = (max(F(0), center-allowance), min(F(1), center+allowance))
    check('synthetic noisy interval has compatible values', clipped[0] < clipped[1], 'synthetic-noise')
    check('synthetic noisy center itself has no allowed inverse', not F(0) <= center <= F(1), 'synthetic-noise')
    check('correct clipped inverse interval', clipped == (F(1, 2), F(1)), 'synthetic-noise')

    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        root/'paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md',
        root/'experiments/regular_optical_bounds_control.py',
        root/'paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md',
        root/'paper/PHYSICAL_DICTIONARY_CERTIFICATION.md',
    ]
    report = {
        'passed': all(c['passed'] for c in checks),
        'scope': 'Exact symbolic coefficients, finite-field division and synthetic rotor/noise controls only. No optical forward evaluations, inverse decisions, observation arrays or archive inputs.',
        'check_count': len(checks),
        'checks': checks,
        'irreducibility_certificate': {
            'rational_coefficients_ascending': coefficients,
            'prime': prime,
            'monic_coefficients_ascending': normalized,
            'all_linear_values': linear_values,
            'all_monic_quadratic_remainders': quadratic_remainders,
        },
        'closure_verdict': 'Conditional terminal rotor reconstruction is exact; complete upstream full18 finite-scan confinement remains unproved. T5 is not closed.',
        'source_sha256': {str(s.relative_to(root)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }
    out = root/'experiments/results/t5_terminal_rotor_2026_09_17/t5_terminal_rotor_control.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    print(json.dumps({'passed': report['passed'], 'check_count': len(checks), 'report': str(out)}, indent=2))
    if not report['passed']:
        raise AssertionError([c['name'] for c in checks if not c['passed']])


if __name__ == '__main__':
    main()
