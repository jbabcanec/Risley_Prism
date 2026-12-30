"""Exact construction showing why sample-zero upstream exposure cannot close.

This is a weak physical boundary trace matching ONLY nominal sample zero.
It is NOT a compatible rival for the complete record. No parameters are
searched: the construction uses fixed rational slopes and one exact formula.
"""
from pathlib import Path
from fractions import Fraction as Q
import argparse
import hashlib
import json
import math
import mpmath as mp
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT.parent.parent / 'continuation_2026_10_12' / 'curvature_certificate'


def endpoints(value):
    lo = math.nextafter(float(value.a), -math.inf)
    hi = math.nextafter(float(value.b), math.inf)
    return {'lower': str(Q.from_float(lo)), 'upper': str(Q.from_float(hi)),
            'display_lower': lo, 'display_upper': hi}


def evaluate():
    mp.iv.dps = 90
    I = mp.iv.mpf
    cached = LOCAL / 'interval_optics_enclosures.npz'
    saved = json.loads((LOCAL / 'passed_certificate.json').read_text())
    assert hashlib.sha256(cached.read_bytes()).hexdigest() == saved['input_sha256'][cached.name]
    data = np.load(cached)
    target = I([float(data['center_value_lo'][0]), float(data['center_value_hi'][0])])
    # The nominal y coordinate at sample zero is exactly 2: all face slopes
    # and the incident ray have zero transverse-y component at that sample.
    assert data['center_value_lo'][1] <= 2 <= data['center_value_hi'][1]

    n = I(9)/5
    nu = n*n-1
    t = I(2)/5
    u1, u3 = I(1)/5, -I(8)/25
    gap = I(2)
    q, z = t/mp.iv.sqrt(1+t*t), 1/mp.iv.sqrt(1+t*t)
    p = I(1)+6*t
    guards = {}

    def regular_prism(p, q, u):
        H = mp.iv.sqrt(n*n-q*q)
        P = H-u*q
        Delta = P*P-(1+u*u)*nu
        assert float(Delta.a) > 0
        E = mp.iv.sqrt(Delta)
        c = nu/(P+E)
        Qout, Zout = q+u*c, H-c
        pe = p+q*(3+u*p)/P
        return pe, Qout, Zout, E, Delta, P

    pe1, q1, z1, r1, delta1, P1 = regular_prism(p, q, u1)
    p1 = pe1+(q1/z1)*(gap-u1*pe1)
    H2 = mp.iv.sqrt(n*n-q1*q1)
    u2 = z1*z1/(q1*H2+mp.iv.sqrt(nu))
    P2 = H2-u2*q1
    pe2 = p1+q1*(3+u2*p1)/P2
    # Delta2=0 by the identity audited below. Positive output lies along
    # the exit face. The exact rank-collapse identity gives p2=gap/u2.
    q2 = 1/mp.iv.sqrt(1+u2*u2)
    z2 = u2*q2
    p2 = gap/u2
    pe3, q3, z3, r3, delta3, P3 = regular_prism(p2, q2, u3)
    distance = (target-pe3)*z3/q3+u3*pe3

    guards.update(
        glass1=n*n-q*q, glass2=n*n-q1*q1, glass3=n*n-q2*q2,
        P1=P1, P2=P2, P3=P3, Delta1=delta1, Delta3=delta3,
        incoming_axial=z, axial1=z1, axial2=z2, axial3=z3,
        internal1=3+u1*p, external1=gap-u1*pe1,
        internal2=3+u2*p1, external2=gap-u2*pe2,
        internal3=3+u3*p2, external3=distance-u3*pe3)
    assert all(float(value.a)>0 for value in guards.values())
    wedge_limit = mp.iv.tan(mp.iv.pi/10)
    assert float(u1.b)<float(wedge_limit.a)
    assert float(u2.a)>0 and float(u2.b)<float(wedge_limit.a)
    assert float((-u3).b)<float(wedge_limit.a)
    assert float(t.b)<float(mp.iv.tan(5*mp.iv.pi/36).a)
    assert 50<float(distance.a) and float(distance.b)<200

    # Clearing the positive critical-slope denominator leaves this polynomial.
    hs, qs, zs, ss, nus = sp.symbols('H q z s nu')
    expression = sp.expand((hs*qs+ss)**2-2*hs*qs*(hs*qs+ss)+(qs*qs-nus)*zs*zs)
    reduced = sp.expand(expression.subs(hs**2, nus+zs**2).subs(ss**2, nus))
    assert sp.expand(reduced-nus*(1-qs*qs-zs*zs)) == 0

    # This trace is constant for N=(0,0,0), and therefore excluded by the
    # other observations. This lower bound uses exact saved dyadic endpoints.
    lower = Q.from_float(float(data['center_value_lo'][0]))
    lower -= min(Q.from_float(float(v)) for v in data['center_value_hi'][0::2])
    assert lower > Q(1,100000000)
    result = {
        'schema': 'sample-zero-upstream-critical-obstruction-v1',
        'complete_record_compatible': False,
        'meaning': 'A one-sample optical superset still contains a prism-2 critical point; all-sample constraints are essential.',
        'exact_construction': {
            'n': ['9/5']*3, 'beam_slopes': ['2/5','0'],
            'signed_wedge_slopes': ['1/5','z1^2/(q1*sqrt(n^2-q1^2)+sqrt(n^2-1))','-8/25'],
            'speeds': ['0']*3, 'phases': ['0']*3, 'source': ['1','2'],
            'gap': '2', 'distance': '(F_nominal_x(0)-p_exit3)*Z3/q3+u3*p_exit3'},
        'critical_identity_symbolically_verified': True,
        'critical_prism': 2, 'critical_ratio_exact': '0',
        'u2': endpoints(u2), 'distance': endpoints(distance),
        'final_ratio': endpoints(r3/z3),
        'other_strict_physical_guards': {name:endpoints(value) for name,value in guards.items()},
        'first_sample_fit': 'Exact by definition of distance; y=2 exactly.',
        'full_record_residual_lower_exact': str(lower),
        'full_record_residual_lower_display': math.nextafter(float(lower), -math.inf),
        'strict_interpretation': 'Nearby strictly transmitted traces matching sample zero follow by reducing u2 slightly and solving the same affine distance equation; strict guards and prior margins persist by continuity.',
        'arithmetic': 'mpmath.iv at90dps with outward dyadic endpoint conversion; exact symbolic critical identity and rational residual comparison.',
        'cache_sha256': hashlib.sha256(cached.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    result=evaluate()
    path=ROOT/'upstream_exposure_obstruction.json'
    if args.verify:
        assert json.loads(path.read_text())==result
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: fixed critical prism-2 construction matches nominal sample zero within the original prior.')
    print('Distance interval:',result['distance']['display_lower'],result['distance']['display_upper'])
    print('Full record rejects it; residual lower bound:',result['full_record_residual_lower_display'])


if __name__=='__main__':
    main()
