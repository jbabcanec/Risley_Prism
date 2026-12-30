"""Bounded algebra/interval controls for the normal-incidence slice inverse.

No archive, optimizer, recovery battery, statistical bound, or full18 claim.
The interval control encloses ALL compatible known-normal slice candidates
inside its declared positive distance prior. Arithmetic uses ivx's A-fp
contract only (rational operations and square roots, no libm/BLAS).
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

from fractions import Fraction as F
import json
from pathlib import Path
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.ivx import IvDual, MarginError


def iv(value, radius=0):
    return IvDual.const(float(value), 0, rad=float(radius))


def endpoints(value):
    return [float(value.lower().item()), float(value.upper().item())]


def segment(lo, hi):
    # Outward arithmetic also covers conversion of endpoints to mid/radius.
    assert lo <= hi
    return iv(lo) + (iv(hi) - iv(lo)) * iv(.5, .5)


def positive(value, label):
    lower = endpoints(value)[0]
    if lower <= 0:
        raise MarginError(label, lower)
    return value


def exact_controls():
    r1, r2, r3, r4, Y, n, d, o = sp.symbols('r1 r2 r3 r4 Y n d o', positive=True)
    # The square-root second divided difference, without radical expansion.
    dd = ((r3-r2)/(r3*r3-r2*r2)-(r2-r1)/(r2*r2-r1*r1))/(r3*r3-r1*r1)
    assert sp.factor(dd + 1/((r1+r2)*(r1+r3)*(r2+r3))) == 0
    phi = (r2+r4)*(r3+r4)/((r1+r2)*(r1+r3))
    derivative = sum(sp.diff(phi, r)/(2*r) for r in (r1, r2, r3, r4))
    expected = phi*(1/r2+1/r3)*(1/r4-1/r1)/2
    assert sp.factor(derivative-expected) == 0
    norm_identity = o*o+(n*r1-d)**2-((n*n+1)*r1*r1-2*n*d*r1)
    assert sp.rem(norm_identity, r1*r1-d*d-o*o, r1) == 0
    m, tp, tm, tau = sp.symbols('m tp tm tau')
    even_factor = ((1-m*tp)/(1-m*tau)+(1+m*tm)/(1+m*tau))/2
    expected_factor = (1-m*(tp-tm)/2-m*m*tau*(tp+tm)/2)/(1-m*m*tau*tau)
    assert sp.cancel(even_factor-expected_factor) == 0

    # Reproduce the ALL-u physical noise obstruction with exact fractions.
    N, L, Z, c, H = F(1503,1000), F(7,4), F(7,400), F(49,50), F(1003,500)
    U, V = Z*H/(2*L*L*c), Z/(2*L*L*c)
    bmax = (1+N**5)/(1+c)**2
    bnmax = 2*U/(1+c)**3+5*N**4/(1+c)**2+2*N**5*V/(1+c)**3
    K = bnmax/(5*L*L)+bmax/(5*L*L)*(F(2,5)+2*H/L)
    assert K == F(3705608826597335855693,4550171677734375000000) < 1
    n1 = F(7511,5000)
    a1 = Z/(n1*n1-n1+1)
    d1sq = 25/((n1-1)**2*a1)
    assert a1 == F(437500,43860121)
    assert d1sq == F(438601210000,44135847)
    assert F(99,1000)**2 < a1 < F(1,100)
    assert n1*n1*a1 < F(1,40)
    assert 99**2 < d1sq < 100**2
    assert N*N*Z/L < F(1,40) < 1-c*c
    bound = 5*Z*Z*(n1-F(3,2))/(c*c)
    assert bound == F(11,3136000)
    assert (n1-F(3,2))/2 > F(1,1000)
    return {'symbolic_identities': 'PASS', 'noise_derivative_bound': str(K),
            'uniform_slice_difference_strict_upper': str(bound),
            'midpoint_noise_allowance': str(bound/2),
            'native_glass_minimax_error_lower': str((n1-F(3,2))/2)}


def response(u, A, n, d, Q):
    s = A*u
    m = s/(1-s.sq()).sqrt()
    q = n*s
    cosc = (1-q.sq()).sqrt()
    t = (q-m*cosc)/positive(cosc+m*q, 'forward ray')
    positive(1-m*t, 'exit margin')
    return d*t+Q*(1-m*t)


def divided(values, nodes, i, j):
    return (values[j]-values[i])/positive(nodes[j]-nodes[i], 'node gap')


def second(values, nodes, i, j, k):
    return (divided(values,nodes,j,k)-divided(values,nodes,i,j))/positive(nodes[k]-nodes[i], 'node span')


def phi_at(Y, nodes):
    r = [(x+Y).sqrt() for x in nodes]
    return (r[1]+r[3])*(r[2]+r[3])/((r[0]+r[1])*(r[0]+r[2]))


def bound_distance(nodes, ratio, distance_prior=(50.,200.)):
    bounds = [endpoints(x) for x in nodes]
    lower_corner = [iv(bounds[j][int(j != 3)]) for j in range(4)]
    upper_corner = [iv(bounds[j][int(j == 3)]) for j in range(4)]
    rlo, rhi = endpoints(ratio)
    assert 0 < distance_prior[0] <= distance_prior[1]
    yl = endpoints(iv(distance_prior[0]).sq())[0]
    yu = endpoints(iv(distance_prior[1]).sq())[1]

    # At any tested Y, Phi_-(Y)>R_+ excludes EVERY smaller distance;
    # Phi_+(Y)<R_- excludes EVERY larger distance. Ambiguous tests retain.
    left, right = yl, yu
    for _ in range(64):
        mid = left+(right-left)/2
        if endpoints(phi_at(iv(mid), lower_corner))[0] > rhi:
            left = mid
        else:
            right = mid
    lower = left
    left, right = yl, yu
    for _ in range(64):
        mid = left+(right-left)/2
        if endpoints(phi_at(iv(mid), upper_corner))[1] < rlo:
            right = mid
        else:
            left = mid
    upper = right
    assert lower <= upper
    return segment(lower,upper)


def interval_control(epsilon):
    # One fixed rational synthetic system. All eight observations are
    # represented by an exact-forward enclosure plus the stated allowance.
    A, n, d, Q = iv(1)/5, iv(3)/2, iv(100), iv(2)
    us = [iv(k)/4 for k in range(1,5)]
    odd, even = [], []
    for u in us:
        plus = response(u,A,n,d,Q)+iv(0,epsilon)
        minus = response(-u,A,n,d,Q)+iv(0,epsilon)
        odd.append((plus-minus)/2)
        even.append((plus+minus)/2)
    result = {'epsilon': epsilon, 'truth': {'A': .2, 'n': 1.5, 'd': 100., 'Q': 2.},
              'distance_prior': [50.,200.], 'nodes': [.25,.5,.75,1.]}
    try:
        xs = [positive(o,'odd response').sq() for o in odd]
        zs = [x/u.sq() for x,u in zip(xs,us)]
        b123 = positive(second(zs,xs,0,1,2),'B123')
        b234 = positive(second(zs,xs,1,2,3),'B234')
        ratio = b123/b234
        result['B123'] = endpoints(b123)
        result['ratio'] = endpoints(ratio)
        Y = bound_distance(xs,ratio)
        ds = Y.sqrt()
        rs = [(x+Y).sqrt() for x in xs]
        D = b123*(rs[0]+rs[1])*(rs[0]+rs[2])*(rs[1]+rs[2])
        C = divided(zs,xs,0,1)+D/(rs[0]+rs[1])
        K = 2*ds*C/positive(D,'D')
        ns = (K+(K.sq()-4).sqrt())/2
        As = (D/(2*ns*ds)).sqrt()
        ms = As*us[0]/(1-(As*us[0]).sq()).sqrt()
        Qs = even[0]/positive(1-ms*odd[0]/ds,'offset denominator')
        result['enclosures'] = {key:endpoints(value) for key,value in
                                [('A',As),('n',ns),('d',ds),('Q',Qs)]}
        for key, truth in result['truth'].items():
            lo,hi = result['enclosures'][key]
            assert lo <= truth <= hi, (key,lo,truth,hi)
        result['status'] = 'ENCLOSED_WITHIN_DECLARED_NORMAL_CLASS'
    except MarginError as exc:
        result['status'] = 'INCONCLUSIVE'
        result['failed_margin'] = str(exc)
    return result


def main():
    result = {'scope': 'Known-normal-incidence frozen slice only; T5 remains open.',
              'arithmetic_contract': 'ivx A-fp; no trigonometric or BLAS operations',
              'exact': exact_controls(),
              'interval': [interval_control(e) for e in [0.,1e-12,1e-10,1e-8,1e-6]]}
    destination = ROOT/'experiments/results/structured_last_prism_2026_09_22/control.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
