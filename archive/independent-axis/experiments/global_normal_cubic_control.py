"""Exact global cubic-invariant algebra and outward readout controls.

Only formal coefficients are evaluated. No optical record or inverse case
is evaluated, and coefficient error is not called measurement error.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cubic_coefficient_rank_control import normal_odd_cubic
from quadratic_jet_rank_control import normal_beam_column
from risley_lattice.global_normal_cubic import (enclose_normal_hardware,
    glass_invariant, monotone_index_enclosure, NormalJetIncompatible,
    NormalReadoutUnresolved, REQUIRED_CUBICS)


def rational(value):
    value = sp.Rational(value)
    return F(int(value.p), int(value.q))


def packed(value):
    return dict(lower=str(value.lower), upper=str(value.upper),
                width=float(value.width))


def main():
    A = sp.symbols('A1 A2 A3')
    n = sp.symbols('n1 n2 n3')
    d, g = sp.symbols('d g')
    coefficients, powers = normal_odd_cubic(A, n, d, g)
    q = dict(zip(powers, coefficients))
    l1, l2, l3 = coefficients[:3]
    D = sp.factor(q[1, 0, 2]*l2-q[0, 1, 2]*l1)
    H = sp.factor(q[2, 0, 1]*l2*l2+q[0, 2, 1]*l1*l1-q[1, 1, 1]*l1*l2)
    rho = sp.factor(q[0, 0, 3]*H/D**2)
    expected = 3*(n[2]**3+1)/(n[2]*(3*n[2]+1)**2)
    assert sp.factor(rho-expected) == 0
    derivative = sp.factor(sp.diff(expected, n[2]))
    assert sp.factor(derivative-3*(2*n[2]**3-9*n[2]-1)
                     /(n[2]**2*(3*n[2]+1)**3)) == 0
    # The derivative numerator is increasing on the entire native interval,
    # since6*(13/10)^2-9>0, and its upper endpoint is negative.
    assert 6*F(13, 10)**2-9 > 0
    T_hi = 2*F(9, 5)**3-9*F(9, 5)-1
    assert T_hi < 0
    derivative_lower = -3*T_hi/(F(9, 5)**2*(3*F(9, 5)+1)**3)
    assert derivative_lower == F(4325, 221184)
    # Explicit factors prove D cannot vanish for any nonzero signed wedges,
    # n_i>1,d>0,g>0; no local derivative/root hypothesis is needed.
    expected_D = (-A[0]*A[1]*A[2]**2*d*(n[0]-1)*(n[1]-1)
                  *(n[2]-1)*(3*n[2]+1)*(g+3/n[1])/2)
    assert sp.factor(D-expected_D) == 0
    beam = normal_beam_column(A, n, d, g, 0)
    even_determinant = sp.factor(beam[6]+beam[0]*A[2]**2*(n[2]-1))
    expected_even = A[2]**2*d*(n[2]-1)*(3*n[2]+1)/2
    assert sp.factor(even_determinant-expected_even) == 0
    # Old(U,V) pair has a real fold INSIDE the physical prior. At n3=7/4,
    # the determinant numerator is-(392r²-1865r+1737)/128.
    r = sp.symbols('r')
    nn = n[2]; c = nn-1; K = nn*nn-nn+1
    U = c*((3*nn+1)/r-2)/K
    V = c*c*(3*(nn+1)/r**2-2/r)/(nn*K)
    determinant = sp.factor(sp.diff(U, nn)*sp.diff(V, r)
                            -sp.diff(U, r)*sp.diff(V, nn))
    fold = (sp.Rational(1865)-sp.sqrt(754609))/784
    assert sp.simplify(determinant.subs({nn:sp.Rational(7,4), r:fold})) == 0
    # sqrt containment proves1.26<fold<1.28; at d50 its g is in[11,13].
    assert 868**2 < 754609 < 869**2
    fold_lo, fold_hi = F(1865-869,784), F(1865-868,784)
    assert F(11) < 50*(fold_lo-1)-F(12,7)
    assert 50*(fold_hi-1)-F(12,7) < 13

    fixtures = [
        (F(1,10), F(1,8), -F(1,12), F(7,5), F(3,2), F(8,5), F(100), F(6)),
        (-F(1,20), F(3,20), F(1,8), F(13,10), F(9,5), F(13,10), F(50), F(2)),
        (F(1,5), -F(1,7), -F(1,10), F(9,5), F(13,10), F(9,5), F(200), F(15)),
        (F(1,10), F(1,9), F(1,8), F(3,2), F(3,2), F(7,4), F(50), F(12)),
        (F(1,10**6), F(1,8), -F(1,12), F(7,5), F(3,2), F(8,5), F(100), F(6)),
    ]
    rows = []
    for values in fixtures:
        subs = dict(zip((*A, *n, d, g), map(sp.Rational, values)))
        coeff = [rational(v.subs(subs)) for v in coefficients]
        exactq = dict(zip(powers, coeff))
        readout = enclose_normal_hardware(coeff[:3], exactq)
        assert all(b.lower <= v <= b.upper
                   for b, v in zip(readout['hardware'], values))
        assert max(b.width for b in readout['hardware']) < F(1, 10**18)
        rows.append(dict(shape8=list(map(str, values)),
                         enclosures=[packed(b) for b in readout['hardware']],
                         invariant=packed(readout['invariant'])))

    # Bounded arbitrary coefficient error: intervals must retain every true
    # exact coefficient/hardware coordinate; no coefficient independence is
    # required for containment. This is NOT a native record error theorem.
    values = fixtures[0]
    subs = dict(zip((*A, *n, d, g), map(sp.Rational, values)))
    coeff = [rational(v.subs(subs)) for v in coefficients]
    exactq = dict(zip(powers, coeff))
    err = F(1, 10**12)
    bounded = enclose_normal_hardware([(v-err,v+err) for v in coeff[:3]],
        {p:(exactq[p]-err,exactq[p]+err) for p in REQUIRED_CUBICS})
    assert all(b.lower <= v <= b.upper for b,v in zip(bounded['hardware'],values))
    inconsistent_rejected = False
    try:
        monotone_index_enclosure(F(1),F(2))
    except NormalJetIncompatible:
        inconsistent_rejected = True
    zero_refused = False
    try:
        enclose_normal_hardware([0,coeff[1],coeff[2]],exactq)
    except NormalReadoutUnresolved:
        zero_refused = True
    assert inconsistent_rejected and zero_refused
    paths = [Path(__file__),ROOT/'risley_lattice/global_normal_cubic.py',
             ROOT/'risley_lattice/validated_arithmetic.py',
             ROOT/'experiments/cubic_coefficient_rank_control.py',
             ROOT/'experiments/quadratic_jet_rank_control.py']
    report = dict(scope='Global normal exact-coefficient hardware inverse; no optical records',
        symbolic_mixed_denominator=str(D),symbolic_mixed_curvature=str(H),
        invariant=str(rho),invariant_derivative=str(derivative),
        full_glass_prior=['13/10','9/5'],unique_root_on_full_glass_prior=True,
        invariant_inverse_lipschitz_upper=str(1/derivative_lower),
        no_local_hardware_center_used=True,normal_incidence_required=True,
        nonzero_wedges_required=True,source_position_required=False,
        old_two_ratio_fold=dict(last_index='7/4',distance=50,
                               lever_ratio_exact=str(fold),gap_interval=[11,13]),
        full_normal_hardware_odd_rank=8,
        centered_source_normal_beam_full_shape_rank=12,
        even_source_beam_determinant=str(even_determinant),
        exact_coefficient_controls=rows,
        uncertain_coefficient_control=dict(input_halfwidth=str(err),
            output_enclosures=[packed(b) for b in bounded['hardware']],
            maximum_hardware_interval_width=float(max(b.width for b in bounded['hardware']))),
        inconsistent_invariant_refused=inconsistent_rejected,zero_linear_refused=zero_refused,
        optical_record_evaluations=0,moving_record_coefficient_readout_proved=False,
        all18_practical_recovery_proved=False,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    path = ROOT/'experiments/results/constructive_turbo_2026_09_22/global_normal_cubic.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(output=str(path),invariant=str(rho),
                         full_prior_root_unique=True,exact_controls=len(rows),
                         maximum_uncertain_hardware_width=report['uncertain_coefficient_control']['maximum_hardware_interval_width'],
                         optical_record_evaluations=0),indent=2))


if __name__ == '__main__':
    main()
