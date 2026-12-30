"""Exact coefficient and synthetic-normal controls, never optical records."""
from fractions import Fraction as F
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'risley_lattice/rotor_disk_feasibility.py'
spec = importlib.util.spec_from_file_location('rotor_disk', SOURCE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def reference_feasible(rows, radius2):
    """Independent exhaustive active-face enumeration, without the sweep."""
    candidates = [(F(0), F(0))]
    for a, b, c in rows:
        norm = a*a+b*b
        if norm:
            candidates.append((a*c/norm, b*c/norm))
    for (a, b, c), (d, e, f) in itertools.combinations(rows, 2):
        det = a*e-b*d
        if det:
            candidates.append(((c*e-b*f)/det, (a*f-c*d)/det))
    return any(x*x+y*y <= radius2 and all(a*x+b*y <= c for a, b, c in rows)
               for x, y in candidates)


def main():
    checks, witnesses = [], []

    def check(name, result):
        checks.append(dict(name=name, passed=bool(result)))
        if not result:
            raise AssertionError(name)

    cases = [
        ('empty constraints', [], F(1)),
        ('zero row contradiction', [(0, 0, -1)], F(1)),
        ('two parallel contradictions', [(1, 0, 0), (-1, 0, -1)], F(4)),
        ('three-face contradiction', [(-1, 0, -1), (0, -1, -1), (1, 1, 1)], F(100)),
        ('one-face disk separation', [(-1, 0, -2)], F(1)),
        ('two-face disk separation', [(-1, 0, -1), (0, -1, -1)], F(3, 2)),
        ('disk tangency retained', [(-1, 0, -1)], F(1)),
        ('vertex circle equality', [(-1, 0, -1), (0, -1, -1)], F(2)),
        ('zero-radius origin', [(1, 0, 0), (0, -1, 0)], F(0)),
        ('zero-radius exclusion', [(-1, 0, -1)], F(0)),
        ('singleton point', [(1, 0, 1), (-1, 0, -1), (0, 1, 0), (0, -1, 0)], F(1)),
        ('redundant and parallel', [(-1, 0, -1), (-2, 0, -2), (-1, 0, 0), (0, 0, 0)], F(1)),
    ]
    certificate_kinds = set()
    maximum_support = dict(halfplane_exclusion=0, disk_exclusion=0)
    for name, raw, radius in cases:
        rows = tuple(tuple(F(v) for v in r) for r in raw)
        for order in set(itertools.permutations(rows)):
            answer = mod.solve_disk(order, radius)
            cert = answer['certificate']
            check(name+' agrees with independent active-set enumeration',
                  answer['feasible'] == reference_feasible(order, radius))
            certificate_kinds.add(cert['kind'])
            if cert['kind'] in maximum_support:
                maximum_support[cert['kind']] = max(maximum_support[cert['kind']], len(cert['multipliers']))
            witnesses.append(dict(name=name, rows=order, radius2=radius, certificate=cert))

    rng = random.Random(20260927)
    random_cases = 800
    for case in range(random_cases):
        rows = tuple(tuple(F(rng.randint(-7, 7), rng.randint(1, 5)) for _ in range(3))
                     for _ in range(rng.randint(0, 12)))
        radius = F(rng.randint(0, 20), rng.randint(1, 9))
        answer = mod.solve_disk(rows, radius)
        check('rational polytope control '+str(case),
              answer['feasible'] == reference_feasible(rows, radius))
        cert = answer['certificate']
        if cert['kind'] in maximum_support:
            maximum_support[cert['kind']] = max(maximum_support[cert['kind']], len(cert['multipliers']))
        witnesses.append(dict(name='rational coefficient '+str(case), rows=rows,
                              radius2=radius, certificate=cert))

    h, z = F(1, 5), (F(3, 20), F(1, 100))
    step = ((1-h*h)/(1+h*h), 2*h/(1+h*h))
    rectangles, point = [], z
    noise = F(1, 10000)
    for _ in range(200):
        rectangles.append(tuple((value-noise, value+noise) for value in point))
        point = (point[0]*step[0]-point[1]*step[1], point[0]*step[1]+point[1]*step[0])
    rotor_results = []
    for speed, sign, expected in ((h, 1, True), (-h, 1, False), (h, -1, False)):
        rows = mod.rational_rotor_rows(rectangles, speed, phase_tangent=F(1, 3), sign=sign)
        started = time.perf_counter()
        answer = mod.solve_disk(rows, F(1, 16))
        elapsed = time.perf_counter()-started
        check('200 common normal rectangles '+str((speed, sign)), answer['feasible'] == expected)
        check('802 constraints retained', len(rows) == 802)
        rotor_results.append(dict(half_tangent=speed, sign=sign, seconds=elapsed, **answer))
        witnesses.append(dict(name='synthetic normals '+str((speed, sign)), rows=rows,
                              radius2=F(1, 16), certificate=answer['certificate']))
    zero_rectangles = [((0, 0), (0, 0))]*200
    for speed in (F(-1, 2), F(0), F(1, 2)):
        rows = mod.rational_rotor_rows(zero_rectangles, speed, phase_tangent=F(1, 3), sign=-1)
        check('zero wedge retains arbitrary tested speed '+str(speed), mod.solve_disk(rows, F(1, 16))['feasible'])

    check('corrupted feasible point rejected', not mod.verify_certificate(
        [(1, 0, 0)], F(1), dict(kind='feasible', point=(F(1), F(0)))))
    check('negative dual multiplier rejected', not mod.verify_certificate(
        [(1, 0, 1)], F(1), dict(kind='halfplane_exclusion', multipliers=((0, F(-1)),))))
    check('tangent disk cannot be excluded', not mod.verify_certificate(
        [(-1, 0, -1)], F(1), dict(kind='disk_exclusion', multipliers=((0, F(1)),))))
    check('out-of-range row rejected', not mod.verify_certificate(
        [], F(1), dict(kind='halfplane_exclusion', multipliers=((0, F(1)),))))
    check('all three certificate types exercised', certificate_kinds == {'feasible', 'halfplane_exclusion', 'disk_exclusion'})
    check('short halfplane witness bound', maximum_support['halfplane_exclusion'] <= 3)
    check('short disk witness bound', maximum_support['disk_exclusion'] <= 2)
    for bad in (0.1, True, '1/2'):
        rejected = False
        try:
            mod.solve_disk([(1, 0, bad)], F(1))
        except TypeError:
            rejected = True
        check('inexact input rejected '+repr(bad), rejected)

    report = dict(status='PASS', checks=checks, random_rational_cases=random_cases,
                  synthetic_normal_samples=200, rotor_results=rotor_results,
                  maximum_certificate_support=maximum_support,
                  native_algebraic_angle_caps_substituted=False,
                  optical_records_evaluated=0, full18_recovery_proved=False,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (SOURCE, Path(__file__))})
    out = ROOT/'experiments/results/universal_attack_2026_09_27'
    out.mkdir(parents=True, exist_ok=True)

    def encode(value):
        if isinstance(value, F):
            return str(value)
        raise TypeError(type(value).__name__)

    evidence = out/'rotor_disk_witnesses.json'
    evidence.write_text(json.dumps(witnesses, default=encode, indent=2)+'\n', encoding='utf-8')
    report['witness_file_sha256'] = hashlib.sha256(evidence.read_bytes()).hexdigest()
    (out/'rotor_disk_control.json').write_text(json.dumps(report, default=encode, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'random_rational_cases', 'rotor_results',
                                           'maximum_certificate_support', 'optical_records_evaluated')}, default=encode))


if __name__ == '__main__':
    main()
