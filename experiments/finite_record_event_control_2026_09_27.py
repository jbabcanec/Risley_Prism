"""Exact terminal rotor event algebra; no optical model or scan is evaluated."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import random
import sympy as S

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / 'risley_lattice/rotor_disk_feasibility.py'
spec = importlib.util.spec_from_file_location('exact_rotor_disk', CHECKER)
disk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(disk)
SWEEP = ROOT / 'risley_lattice/rotor_event_projection.py'
spec_sweep = importlib.util.spec_from_file_location('exact_rotor_events', SWEEP)
sweep = importlib.util.module_from_spec(spec_sweep)
spec_sweep.loader.exec_module(sweep)


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def det(a, b):
    return a[0]*b[1] - a[1]*b[0]


def helly_feasible(rows, radius2):
    """Independent unit-normal Boolean criterion, with no projection search."""
    assert all(dot(a, a) == 1 for a in rows)
    for a in rows:
        if a[2] < 0 and a[2]**2 > radius2:
            return False
    for a, b in combinations(rows, 2):
        d, rho = det(a, b), dot(a, b)
        if not d:
            if rho == -1 and a[2]+b[2] < 0:
                return False
            continue
        li, lj = rho*b[2]-a[2], rho*a[2]-b[2]
        circle = a[2]**2+b[2]**2-2*a[2]*b[2]*rho-radius2*d*d
        if li >= 0 and lj >= 0 and circle > 0:
            return False
    for a, b, c in combinations(rows, 3):
        lam = (det(b, c), -det(a, c), det(a, b))
        value = lam[0]*a[2]+lam[1]*b[2]+lam[2]*c[2]
        for orientation in (-1, 1):
            if all(orientation*w >= 0 for w in lam) and orientation*value < 0:
                return False
    return True


def normal_from_half_tangent(h):
    return ((1-h*h)/(1+h*h), 2*h/(1+h*h))


def main():
    checks = []

    def check(name, value):
        checks.append(dict(name=name, passed=bool(value)))
        if not value:
            raise AssertionError(name)

    # Direct unrestricted-vector identities verify the cofactor signs.
    x1, y1, x2, y2, x3, y3, b1, b2, b3, radius2 = S.symbols(
        'x1 y1 x2 y2 x3 y3 b1 b2 b3 radius2', real=True)
    a, b, c = (x1, y1), (x2, y2), (x3, y3)
    d = det(a, b)
    lam = (det(b, c), -det(a, c), d)
    check('two cofactor vector identities', all(S.expand(sum(
        lam[j]*v[jj] for j, v in enumerate((a, b, c)))) == 0 for jj in (0, 1)))
    numerator = (b1*y2-b2*y1, b2*x1-b1*x2)
    check('pair row identities', S.expand(dot(a, numerator)-b1*d) == 0
          and S.expand(dot(b, numerator)-b2*d) == 0)
    triple = b1*det(b, c)-b2*det(a, c)+b3*d
    check('pair row residual sign', S.expand(dot(c, numerator)-b3*d+triple) == 0)

    # Laurent representation checks the degree reduction with sample199 present.
    z = S.symbols('z', nonzero=True)
    ns = []
    for k, q in ((0, S.Rational(3, 5)+S.I*S.Rational(4, 5)),
                 (7, S.I), (199, -S.Rational(5, 13)+S.I*S.Rational(12, 13))):
        w = q*z**(-k)
        wbar = S.conjugate(q)*z**k
        ns.append(((w+wbar)/2, (w-wbar)/(2*S.I)))
    ds = S.expand(det(ns[0], ns[1]))
    rho = S.expand(dot(ns[0], ns[1]))
    pair_num = (b1*ns[1][1]-b2*ns[0][1], b2*ns[0][0]-b1*ns[1][0])
    check('unit Laurent normals', all(S.expand(dot(n, n)-1) == 0 for n in ns))
    check('unit pair norm identity', S.expand(dot(pair_num, pair_num)
          -(b1*b1+b2*b2-2*b1*b2*rho)) == 0)
    li, lj = rho*b2-b1, rho*b1-b2
    check('pair KKT identity', all(S.expand(pair_num[j]*ds
          +li*ns[0][j]+lj*ns[1][j]) == 0 for j in (0, 1)))

    events = {}
    for i, j in combinations(range(3), 2):
        dij = S.expand(det(ns[i], ns[j]))
        rij = S.expand(dot(ns[i], ns[j]))
        bi, bj = (b1, b2, b3)[i], (b1, b2, b3)[j]
        events[f'D{i}{j}'] = dij
        events[f'B{i}{j}'] = S.expand(bi*rij-bj)
        events[f'C{i}{j}'] = S.expand(bi*bi+bj*bj-2*bi*bj*rij-radius2*dij*dij)
    events['T012'] = S.expand(b1*det(ns[1], ns[2])-b2*det(ns[0], ns[2])
                              +b3*det(ns[0], ns[1]))
    degrees = {}
    for name, expr in events.items():
        degree = max(abs(int(term.as_powers_dict().get(z, 0)))
                     for term in S.Add.make_args(expr))
        degrees[name] = degree
        check(name+' uses only difference frequencies', degree <= (398 if name[0] == 'C' else 199))

    # Formula at maximal lag: after positive-denominator half-angle transform,
    # no event's polynomial degree can exceed twice its Laurent radius.
    h = S.symbols('h', real=True)
    for dtest in (0, 1, 7, 199, 398):
        # (1+h^2)^d z^d = (1+i*h)^(2d), with z=(1+i*h)/(1-i*h).
        plus = S.Poly((1+S.I*h)**(2*dtest), h)
        minus = S.Poly((1-S.I*h)**(2*dtest), h)
        check('half-angle degree '+str(dtest), plus.degree() <= 2*dtest
              and minus.degree() <= 2*dtest)

    # Native sector and speed endpoints are genuinely algebraic constants.
    s18 = (S.sqrt(5)-1)/4
    check('native sine18 minimal polynomial', S.simplify(4*s18*s18+2*s18-1) == 0)
    cap_poly = S.Poly(sum((-1)**j*math.comb(20, 2*j)*h**(2*j) for j in range(11)), h)
    check('native half-speed-cap polynomial has ten positive simple roots',
          cap_poly.count_roots(0, S.oo) == 10 and S.gcd(cap_poly, cap_poly.diff()).degree() == 0)
    # tan(7*pi/40) is the fourth positive root, by cos(20*atan(h))=0.
    check('native half-speed cap isolating interval', cap_poly.count_roots(F(3, 5), F(5, 8)) == 1
          and cap_poly.count_roots(0, F(3, 5)) == 3)

    # Compare independent Helly Boolean formula with parent fixed-speed solver.
    rng = random.Random(20260927)
    for case in range(500):
        rows = []
        for _ in range(rng.randrange(1, 10)):
            nh = F(rng.randrange(-5, 6), rng.randrange(1, 6))
            nx, ny = normal_from_half_tangent(nh)
            sign = rng.choice((-1, 1))
            rows.append((sign*nx, sign*ny, F(rng.randrange(-5, 6), rng.randrange(1, 6))))
        r2 = F(rng.randrange(0, 12), rng.randrange(1, 5))
        result = disk.solve_disk(rows, r2)
        check('unit-normal Helly equivalence '+str(case),
              helly_feasible(rows, r2) == result['feasible'])

    # A purely geometric two-sample fixture forces an ISOLATED speed h=1/2.
    # Its disk/sector values are synthetic, not substitutes for native caps.
    isolated_rectangles = (((F(1), F(1)), (F(0), F(0))),
                           ((F(3, 5), F(3, 5)), (F(4, 5), F(4, 5))))
    c, s = (1-h*h)/(1+h*h), 2*h/(1+h*h)
    xeq = S.Poly(S.together(c-S.Rational(3, 5)).as_numer_denom()[0], h)
    yeq = S.Poly(S.together(s-S.Rational(4, 5)).as_numer_denom()[0], h)
    check('isolated speed exact elimination', S.gcd(xeq, yeq).monic() == S.Poly(h-S.Rational(1, 2), h))
    for q in (F(-1, 2), F(49, 100), F(1, 2), F(51, 100)):
        rows = disk.rational_rotor_rows(isolated_rectangles, q, phase_tangent=F(1, 3))
        check('isolated speed point '+str(q), disk.solve_disk(rows, F(1))['feasible'] == (q == F(1, 2)))

    # A constant zero witness proves all-speed feasibility, not just the probes.
    zero_rectangles = (((F(-1, 10), F(1, 10)), (F(-1, 10), F(1, 10))),)*200
    check('zero branch all-speed proof', all(lo <= 0 <= hi for rect in zero_rectangles for lo, hi in rect))
    for q in (F(-3, 5), F(0), F(3, 5)):
        rows = disk.rational_rotor_rows(zero_rectangles, q, phase_tangent=F(1, 3))
        check('zero witness independently replayed '+str(q), disk.verify_certificate(
            rows, F(1), dict(kind='feasible', point=(F(0), F(0)))))

    # Execute an actual finite event sweep, including algebraic event points.
    def unit_rows(rectangles):
        rows = [(0, F(-3, 5), F(4, 5), F(0)),
                (0, F(-3, 5), F(-4, 5), F(0))]
        for k, ((xl, xu), (yl, yu)) in enumerate(rectangles):
            rows.extend(((k, 1, 0, xu), (k, -1, 0, -xl),
                         (k, 0, 1, yu), (k, 0, -1, -yl)))
        return rows

    executed_sweeps = {}
    isolated = sweep.project_speed(unit_rows(isolated_rectangles), F(1), F(-3, 5), F(3, 5))
    feasible_strata = [v for v in isolated['strata'] if v['feasible']]
    check('executed sweep retains isolated h=1/2 exactly', len(feasible_strata) == 1
          and feasible_strata[0]['kind'] == 'point'
          and feasible_strata[0]['location'] == dict(lower='1/2', upper='1/2', rational=True))
    executed_sweeps['isolated_speed'] = isolated

    noisy_rectangles = (isolated_rectangles[0],
                        ((F(59, 100), F(61, 100)), (F(79, 100), F(81, 100))))
    noisy = sweep.project_speed(unit_rows(noisy_rectangles), F(1), F(-3, 5), F(3, 5))
    expected_lo, expected_hi = S.sqrt(S.Rational(39, 161)), S.sqrt(S.Rational(41, 159))
    for i, stratum in enumerate(noisy['strata']):
        if stratum['kind'] == 'open_interval':
            val = S.Rational(stratum['sample'])
            expected = expected_lo < val < expected_hi
        else:
            box = stratum['location']
            a, b = S.Rational(box['lower']), S.Rational(box['upper'])
            if a <= expected_lo <= b or a <= expected_hi <= b:
                expected = True  # The two exact algebraic endpoints are included.
            elif b < expected_lo or a > expected_hi:
                expected = False
            else:
                expected = True
        check('executed interval sweep exact stratum '+str(i), stratum['feasible'] == bool(expected))
    check('executed interval has feasible open cells', any(v['kind'] == 'open_interval' and v['feasible'] for v in noisy['strata']))
    check('executed interval has algebraic endpoint witnesses', sum(
        v['kind'] == 'point' and v['feasible'] and not v['location']['rational'] for v in noisy['strata']) >= 2)
    executed_sweeps['nonzero_width_interval'] = noisy

    zero_sweep = sweep.project_speed(unit_rows(zero_rectangles[:2]), F(1), F(-3, 5), F(3, 5))
    check('executed zero branch whole speed interval', all(v['feasible'] for v in zero_sweep['strata']))
    executed_sweeps['zero_branch'] = zero_sweep
    tangent_rows = [(0, -1, 0, F(-3, 5)), (0, 0, -1, F(-4, 5))]
    tangent = sweep.project_speed(tangent_rows, F(1), F(-3, 5), F(3, 5))
    check('executed sweep keeps persistent disk tangency', all(v['feasible'] for v in tangent['strata']))
    executed_sweeps['disk_tangency'] = tangent

    m, k = 802, 200
    count = 2*(k-1)*(math.comb(m, 3)+5*math.comb(m, 2))
    check('explicit event count', count == 34729322790)
    result = dict(schema='risley.finite_terminal_event_control.v1', all_passed=True,
                  checks=checks, symbolic_event_degrees=degrees,
                  executed_rational_coefficient_sweeps=executed_sweeps,
                  native_event_degree_over_coefficient_field=796,
                  conservative_scalar_event_root_bound=count,
                  exact_algebraic_optical_event_sweep_executed=False,
                  optical_evaluations=0, full18_recovery_supplied=False,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), CHECKER, SWEEP)})
    output = ROOT / 'experiments/results/universal_attack_2026_09_27/finite_record_event_control.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(all_passed=True, checks=len(checks), report=str(output),
                          optical_evaluations=0)))


if __name__ == '__main__':
    main()
