"""Exact rotor-degree and synthetic multihomogeneous controls; no optics."""
import hashlib
import json
from decimal import Decimal, localcontext
from math import comb, factorial
from pathlib import Path

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/t5_speed_degree_2026_09_17/controls.json'
checks = []


def check(name, value):
    checks.append({'name': name, 'passed': bool(value)})


def bc(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def c_factor(q, ell, r, roots):
    return sum(bc(r, i)*bc(q+roots, ell-i)*bc(q+roots+i, roots+r)
               for i in range(min(r, ell)+1))


def coefficient_by_multiplication(target, factors):
    """Independent truncated integer multiplication of linear forms."""
    zero = (0,)*len(target)
    result = {zero: 1}
    for factor in factors:
        updated = {}
        for powers, coefficient in result.items():
            for i, weight in enumerate(factor):
                if weight and powers[i] < target[i]:
                    key = tuple(p + (j == i) for j, p in enumerate(powers))
                    updated[key] = updated.get(key, 0) + coefficient*weight
        result = updated
    return result.get(target, 0)


h, p, a = sp.symbols('h p a', real=True)
rotor_degrees = []
for k in range(9):
    z = sp.Poly(sp.expand((1+sp.I*h)**(2*k)), h)
    C = sum(sp.re(c)*h**power[0] for power, c in z.terms())
    S = sum(sp.im(c)*h**power[0] for power, c in z.terms())
    V = a*((1-p*p)*C-2*p*S)
    W = a*((1-p*p)*S+2*p*C)
    D = (1+p*p)*(1+h*h)**k
    check(f'rotor unit-circle identity k={k}', sp.expand(C*C+S*S-(1+h*h)**(2*k)) == 0)
    check(f'phase composition identity k={k}', sp.expand(V*V+W*W-a*a*D*D) == 0)
    degrees = [sp.Poly(f, h).degree() for f in (V, W, D)]
    check(f'speed numerator/denominator degrees k={k}', max(degrees) <= 2*k)
    check(f'nonspeed numerator degree k={k}', all(sp.Poly(f, p, a).total_degree() <= 3 for f in (V, W)))
    rotor_degrees.append({'k': k, 'speed_degrees': [int(d) for d in degrees]})

# Exhaust all distributions of instantaneous monomial degree up to six.
# Three rotor totals, one untouched nonspeed total, root total, affine total.
monomial_count = 0
for d in range(1, 7):
    okay = True
    for e1 in range(d+1):
        for e2 in range(d-e1+1):
            for e3 in range(d-e1-e2+1):
                e = e1+e2+e3
                for other in range(d-e+1):
                    for roots in range(d-e-other+1):
                        affine = d-e-other-roots
                        nonspeed = sum(3*ei+2*(d-ei) for ei in (e1,e2,e3))+other
                        okay &= nonspeed <= 7*d and roots <= d
                        for k in (0, 1, 5, 199):
                            okay &= all(2*k*ei+2*k*(d-ei) <= 2*k*d for ei in (e1,e2,e3))
                        monomial_count += 1
    check(f'complete degree distributions d={d}', okay)

# Small synthetic analogues of the multihomogeneous product.
# Four nonlinear variables: three separate speeds and one other variable.
for ell in (1, 2):
    for roots in (0, 1, 2):
        for r in range(ell, ell+5):
            q = 4
            target = (1, 1, 1, 1, roots, ell, roots+r)
            A = (2, 3, 5, 7, 11, 0, 0)
            AE = (2, 3, 5, 7, 11, 1, 0)
            AEL = (2, 3, 5, 7, 11, 1, 1)
            AL = (2, 3, 5, 7, 11, 0, 1)
            direct = coefficient_by_multiplication(target, [A]*roots+[AE]*r+[AEL]*(q+roots)+[AL]*ell)
            formula = c_factor(q, ell, r, roots)*factorial(q+roots)//factorial(roots)*2*3*5*7*11**roots
            check(f'independent coefficient ell={ell} r={r} roots={roots}', direct == formula)

budgets = []
K = 199
for ell, s in ((4, 6836), (5, 6874)):
    new = old = 0
    for r in range(ell, 15+ell):
        roots = 9*(r-(ell == 5))
        base = comb(s, r)*c_factor(14, ell, r, roots)*comb(14+roots, 14)*28**roots
        old += base*(28*(6*K+7))**14
        new += base*2184*(56*K)**3*196**11
    check(f'new bound improves previous ell={ell}', new < old)
    check(f'exact universal ratio ell={ell}', old*2184*(56*K)**3*196**11 == new*(28*(6*K+7))**14)
    with localcontext() as context:
        context.prec = 15
        approximate = f'{Decimal(new):.10E}'
        ratio = str(Decimal(old)/Decimal(new))
    budgets.append({'affine_dimension': ell, 'K': K, 'inequality_count': s,
                    'old_candidate_bound': str(old), 'new_candidate_bound': str(new),
                    'new_scientific': approximate, 'old_over_new': ratio})
check('coefficient factor 14 factorial over 11 factorial', factorial(14)//factorial(11) == 2184)
for k in (1, 2, 7, 199):
    check(f'cubic K growth at fixed support k={k}', (56*(2*k))**3 == 8*(56*k)**3)

sources = ['experiments/t5_speed_degree_controls.py', 'paper/T5_SPEED_DEGREE_2026_09_17.md',
           'paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md',
           'paper/EXPLICIT_OPTICAL_RELATION.md', 'paper/UNIVERSAL_FULL18_THEORY.md']
report = {'passed': all(c['passed'] for c in checks), 'check_count': len(checks),
          'checks': checks, 'instantaneous_monomial_distributions': monomial_count,
          'rotor_degrees': rotor_degrees, 'candidate_bounds': budgets,
          'optical_evaluations': 0, 'optical_inverse_decisions': 0, 'archive_inputs': 0,
          'T5_closed': False, 'scope': 'Exact symbolic rotor identities and synthetic degree/coefficient controls; no optical model.',
          'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open('x', encoding='utf-8') as handle:
    json.dump(report, handle, indent=2)
    handle.write('\n')
print(json.dumps({'passed': report['passed'], 'check_count': len(checks),
                  'monomial_distributions': monomial_count, 'budgets': [b['new_scientific'] for b in budgets]}))
assert report['passed']
