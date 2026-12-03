"""Exact prior-only inequality controls; no model import or optical trace."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json


def main():
    checks = []

    def check(name, condition):
        checks.append({'name': name, 'passed': bool(condition)})

    nu = F(181, 100)
    check('first c > 9/10', F(9, 10) < 1 and F(9, 10) ** 2 < F(9, 10))
    check('first B > 6/5', F(13, 10) ** 2 - F(1, 5) > F(6, 5) ** 2)
    check('absolute sx < 1/6', F(1, 50) < F(1, 6) ** 2)
    check('positive h_x', F(9, 10) - F(1, 6) / F(6, 5) > 0)
    check('positive h_phi', F(9, 10) * F(6, 5) - F(1, 6) > 0)
    check('sqrt153805 upper', 153805 < F(1961, 5) ** 2)
    h2upper = F(48761, 100000) + F(3, 2500) * F(1961, 5)
    check('H square bound identity', h2upper == F(3833, 4000))
    check('H upper 979/1000', h2upper < F(979, 1000) ** 2)
    check('chi1 > 1/5', 1-h2upper > F(1, 5) ** 2)
    check('H in decreasing T interval', F(9, 50) > F(1, 10))
    check('sqrt41559 lower', 41559 > 203 ** 2)
    check('sqrt10 upper', 10 < F(19, 6) ** 2)
    z1lower = F(979+3*203, 1000) * F(6, 19)
    check('z1 rational identity', z1lower == F(1191, 2375))
    check('z1 > 1/2', z1lower > F(1, 2))
    check('B > threshold r', F(13, 10) ** 2-1 > F(4, 5) ** 2 and F(4, 5)>F(1, 2))
    check('threshold derivative x positive', nu**2 * F(3, 4) > 1)
    check('threshold derivative t positive', nu**2-1 > 1 and F(1, 3)<1)
    check('sqrt25261 upper', 25261 < 159 ** 2)
    check('sqrt429 upper', 429 < F(83, 4) ** 2)
    stage2 = F(159, 1200) + F(83, 96)
    check('stage2 certificate', stage2 == F(2393, 2400) and stage2 < 1)
    check('stage3 B upper', nu**2-F(143, 144) < F(1511, 1000)**2)
    check('stage3 X upper', F(143, 144) < F(287, 288)**2)
    stage3 = F(1511, 440000) + F(287, 288)
    check('stage3 certificate', stage3 < 1)

    def position_bounds(deltas):
        p = F(8)
        bounds = []
        for g, delta in zip((15, 15, 200), deltas):
            e = (12*p+45)/7
            p = e+(g+e/3)/delta
            bounds.append({'exit': str(e), 'following_flat': str(p)})
        return bounds

    new = position_bounds((F(1, 2), F(1, 12), F(1, 440)))
    old = position_bounds((F(3, 14), F(1, 80), F(1, 23168)))
    for i, (n, o) in enumerate(zip(new, old)):
        check('strictly improved position bound '+str(i+1), F(n['following_flat']) < F(o['following_flat']))
    root = Path(__file__).resolve().parents[1]
    proof = root/'paper/ATTACK_PRIOR_MARGINS_2026_09_17.md'
    out = root/'experiments/results/attack_2026_09_17/prior_margins_control.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {'passed': all(c['passed'] for c in checks), 'checks': checks,
              'scope': 'Exact scalar inequalities and prior-only bound recurrence; no optical evaluations.',
              'sources': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__).resolve(), proof)},
              'new_position_bounds': new, 'previous_position_bounds': old,
              'second_exit_threshold_slack': str(1-stage2),
              'third_exit_threshold_slack': str(1-stage3)}
    with out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({'passed': report['passed'], 'checks': len(checks), 'report': str(out)}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
