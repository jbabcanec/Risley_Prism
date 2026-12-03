"""Symbolic energy/normal identities; no optical trace or physical vector."""
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json

from attack_exact_ambiguity_controls import Poly


def main():
    checks = []

    def check(name, condition):
        checks.append({'name': name, 'passed': bool(condition)})
        if not condition:
            raise AssertionError(name)

    x, b, u, t, n = [Poly.variable(i, 5) for i in range(5)]
    sigma = x*u+b*t
    delta, gap = u-x, b-t
    incoming_energy = x*x+b*b-n*n
    outgoing_energy = u*u+t*t-1
    identities = {
        'deflection energy from ray energies': delta*delta+gap*gap-(n*n+1-2*sigma)-incoming_energy-outgoing_energy,
        'transmitted numerator from outgoing energy': t*gap-u*delta-(sigma-1)+outgoing_energy,
        'reverse numerator from incoming energy': b*gap-x*delta-(n*n-sigma)-incoming_energy,
        'normal contrast factorization': (n*n-sigma)**2-(sigma-1)**2-(n*n-1)*(n*n+1-2*sigma),
        'Gram determinant identity': (x*x+b*b)*(u*u+t*t)-sigma*sigma-(x*t-b*u)**2,
        'normal recovers tangential equation': gap*(u-x)-delta*(b-t),
    }
    for name, expression in identities.items():
        check(name, not expression.coefficients)
    check('wrong transmitted sign rejected', bool((t*gap+u*delta-(sigma-1)+outgoing_energy).coefficients))
    check('deflection length floor', Q(13, 10)-1 == Q(3, 10))
    check('regular transfer denominator floor', Q(13, 10)*(Q(13, 10)-1) == Q(39, 100))
    check('normalization finite-difference constant', 2/Q(3, 10) == Q(20, 3))
    check('glass angle derivative norm bound', 1+Q(5, 4)**2 == Q(41, 16))
    check('glass index derivative bound', Q(181, 100)/Q(4, 5) == Q(181, 80))
    check('positive all-stage vertical denominators', all(d > 0 for d in (Q(1, 2), Q(1, 12), Q(1, 440))))
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), root/'experiments/attack_exact_ambiguity_controls.py',
               root/'paper/ATTACK_RAY_COORDINATES_2026_09_17.md']
    out = root/'experiments/results/attack_2026_09_17/ray_coordinates_control.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {'passed': True, 'checks': checks,
              'scope': 'Free polynomial energy identities and rational proof constants; no optical evaluations.',
              'source_hashes': {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'passed': True, 'checks': len(checks), 'report': str(out)}))


if __name__ == '__main__':
    main()
