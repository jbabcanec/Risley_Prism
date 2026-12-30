"""Finite useful-wedge preseed controls using coefficients/intervals only."""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'

from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from risley_lattice.constructive_preseed_release import (
    higher_order_tail_box,normal_reference_polynomial,
    reference_polynomial_value,project_reference_dft_zero_phase,
    affine_preseed_from_projected_data,certify_polynomial_preseed)
from risley_lattice.constructive_tail_bounds import optical_taylor_tail_box
from risley_lattice.certify_physical_jet import certify_cubic_coefficient_box
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.physical_jet import CUBIC_POWERS
from cubic_coefficient_rank_control import normal_odd_cubic
import sympy as sp


def main():
    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    proposal=json.loads(source.read_text())['startup_boxes'][-1]['certificate']
    center,radii=proposal['center'],proposal['radii']
    coefficient=certify_cubic_coefficient_box(center,radii,left_inverse=proposal['left_inverse_binary'])
    poly=normal_reference_polynomial(center,degree=8)
    assert len(poly)==70 and all(sum(p)%2==1 for p in poly)
    # Independent previously verified cubic recurrence, not the generic
    # rationalized series used to generate the higher reference polynomial.
    exact_center=[sp.Rational(F(v).numerator,F(v).denominator) for v in center]
    independent,powers=normal_odd_cubic(exact_center[:3],exact_center[3:6],exact_center[6],exact_center[7])
    for p,c in zip(powers,independent): assert poly[p]==F(c)
    p4={p:c for p,c in poly.items() if sum(p)<=4}
    projected4=project_reference_dft_zero_phase(p4,F(1,16))
    for axis in projected4:
        assert axis==tuple(p4.get(p,F(0))*F(1,16)**sum(p) for p in CUBIC_POWERS)
    projected8=project_reference_dft_zero_phase(poly,F(1,16))
    assert projected8!=projected4,'Higher reference terms were incorrectly discarded'
    # A specifically finite-grid alias, absent from the continuous torus
    # projection: 5*31=155=-45 mod200 and45=31+12+2. Thus cos^5(theta1)
    # leaks through T1(u1)T1(u2)T2(u3) into the selected quadratic row.
    alias_fixture=project_reference_dft_zero_phase({(5,0,0):F(1)},F(1))
    assert alias_fixture[0][CUBIC_POWERS.index((1,1,0))]==-F(1,16)
    assert alias_fixture[1][CUBIC_POWERS.index((1,1,0))]==0
    assert reference_polynomial_value(poly,F(1,16),(F(0),F(0),F(0)))==0
    # This is only a coefficient identity fixture: observed=reference gives
    # the declared reference, without evaluating a single optical sample.
    assert affine_preseed_from_projected_data(center,proposal['left_inverse_binary'],F(1,16),
                                              projected8,projected8)==tuple(map(F,center))
    try:higher_order_tail_box(center,radii,F(1,3),degree=8)
    except ValueError:pass
    else:raise AssertionError('Inexact binary scale was silently accepted')

    cases=[];tails=[]
    for ep in (F(1,16),F(1,8)):
        physical=optical_taylor_tail_box(center,radii,float(ep))
        generalized4=higher_order_tail_box(center,radii,ep,degree=4)
        assert all(a<=F(b) for a,b in zip(generalized4['remainder_abs_bound'],physical['fourth_order_remainder_abs_bound']))
        for key in ('remainder_shape_derivative_abs_bound','remainder_rotor_derivative_abs_bound'):
            assert all(a<=F(b) for row,oldrow in zip(generalized4[key],physical[key])
                       for a,b in zip(row,oldrow))
        for degree in (4,6,8,10):
            reference=higher_order_tail_box(center,np.zeros(12),ep,degree=degree,
                                            shape_derivatives=False,rotor_derivatives=False)
            if degree in (6,8):
                broad=higher_order_tail_box(center,radii,ep,degree=degree)
                broad['weighted_shape_remainder_derivative_sum']=sum(
                    (a*F(r) for row in broad['remainder_shape_derivative_abs_bound']
                     for a,r in zip(row,radii)),F(0))
                broad['rotor_remainder_derivative_sum']=sum(
                    (a for row in broad['remainder_rotor_derivative_abs_bound'] for a in row),F(0))
                tails.append(broad)
            # All hardware/source/beam coordinates vary over half the box.
            # Noise and rotor-design error share this explicit record budget.
            for speed_radius in (F(0),F(1,200000)):
                case=certify_polynomial_preseed(coefficient,physical,reference,
                        epsilon=ep,speed_radius=speed_radius,fraction=F(1,2),
                        effective_record_error=F(1,10**10),
                        shape_arithmetic_error=F(1,10**6))
                cases.append(case)
    main_case=next(c for c in cases if c['epsilon']==F(1,16) and c['reference_degree']==8
                   and c['estimated_speed_radius']==F(1,200000))
    larger_case=next(c for c in cases if c['epsilon']==F(1,8) and c['reference_degree']==8
                     and c['estimated_speed_radius']==F(1,200000))
    assert main_case['entry_certified'] and main_case['seed_fraction_of_outer_radius']<F(77,100)
    assert larger_case['entry_certified'] and larger_case['seed_fraction_of_outer_radius']<F(96,100)
    assert all(not c['entry_certified'] for c in cases if c['reference_degree']==4)
    assert all(c['true_family_radii'][6]==F(radii[6])/2 for c in cases)
    assert all(min(t['physical_margins'].values())>0 for t in tails)
    polynomial=[dict(power=p,coefficient_exact=str(c)) for p,c in sorted(poly.items())]
    paths=(source,Path(__file__),ROOT/'risley_lattice/constructive_preseed_release.py',
           ROOT/'risley_lattice/constructive_noise_release.py',ROOT/'risley_lattice/constructive_tail_bounds.py')
    report=dict(scope='Useful-wedge affine data entry on explicit local hardware prior, conditional rotor discrepancy budget',
                optical_record_evaluations=0,hardware_reference_is_prior_not_truth=True,
                original_full_prior_covered=False,blind_full18_release_achieved=False,
                center=center,outer_radii=radii,cases=cases,higher_order_broad_tails=tails,
                exact_reference_degree8_polynomial=polynomial,
                native_DFT_projected_reference_two_axes=projected8,
                finite_grid_higher_harmonic_aliases_retained=True,
                concrete_reference_projector_scope='DFT frequencies, zero phases; theorem permits supplied general native projector',
                positive_normal_cubic_identity_checks=len(powers),
                generalized_degree4_tail_and_all_derivatives_checked_against_frozen_implementation=True,
                hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/constructive_release_2026_09_22/preseed.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(out),cases=[dict(epsilon=float(c['epsilon']),degree=c['reference_degree'],
        speed_radius=float(c['estimated_speed_radius']),entry=c['entry_certified'],
        fraction=float(c['seed_fraction_of_outer_radius']),
        error_from_truth=float(c['seed_weighted_error_from_unknown_truth']),
        remaining_record_budget=float(c['available_extra_record_error'])) for c in cases],
        tails=[dict(epsilon=float(t['epsilon']),degree=t['degree'],remainder=float(max(t['remainder_abs_bound'])),
                    shape_sum=float(t['weighted_shape_remainder_derivative_sum']),
                    rotor_sum=float(t['rotor_remainder_derivative_sum'])) for t in tails]),indent=2))


if __name__=='__main__':main()
