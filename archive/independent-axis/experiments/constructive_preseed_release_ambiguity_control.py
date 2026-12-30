"""An exact finite hardware-accuracy obstruction; no optical observations.

Two normal-incidence generators preserve all linear coefficients exactly.
Exact degree-eight polynomial differences and interval derivative remainder
bounds prove overlap of their hard-error observation balls.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'

from fractions import Fraction as F
import hashlib
import json
from math import nextafter,inf
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from risley_lattice.constructive_preseed_release import (higher_order_tail_box,
                                                         normal_reference_polynomial)
from risley_lattice.constructive_error_budget import serializable
from cubic_coefficient_rank_control import normal_odd_cubic
import sympy as sp


def _upper_binary(value):
    value=F(value)
    if value<0:raise ValueError('Expected a nonnegative radius')
    if not value:return 0.
    result=nextafter(float(value),inf)
    assert F(result)>=value
    return result


def main():
    alpha=(F(1,10),F(1,8),-F(1,12))
    indices=(F(7,5),F(3,2),F(8,5));gap=F(6);distance=F(100)
    half_separation=F(11,10000)
    def levers(d):return (d+2*gap+3/indices[1]+3/indices[2],d+gap+3/indices[2],d)
    nominal_levers=levers(distance)
    def point(d):
        a=tuple(x*l/m for x,l,m in zip(alpha,nominal_levers,levers(d)))
        return a+indices+(d,gap,F(0),F(0),F(0),F(0))
    minus,plus=(point(distance-half_separation),point(distance+half_separation))
    delta=tuple(abs(a-b) for a,b in zip(minus,plus))
    linear=tuple(a*(n-1)*l for a,n,l in zip(alpha,indices,nominal_levers))
    for x in (minus,plus):
        assert tuple(a*(n-1)*l for a,n,l in zip(x[:3],indices,levers(x[6])))==linear
    assert plus[6]-minus[6]>2*F(1,1000)
    # Exact rational midpoint/radius are enclosed in a binary interval box.
    # Its convexity encloses the endpoint segment used by the mean-value
    # theorem. The preserved-linear-coefficient curve need not be followed.
    centers=tuple(float((a+b)/2) for a,b in zip(minus,plus))
    radii=tuple(_upper_binary(max(abs(F(c)-a),abs(F(c)-b)))
                for c,a,b in zip(centers,minus,plus))
    for c,r,a,b in zip(centers,radii,minus,plus):
        assert F(c)-F(r)<=min(a,b)<=max(a,b)<=F(c)+F(r)
    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    prior=json.loads(source.read_text())['startup_boxes'][-1]['certificate']
    for point_value in (minus,plus):
        assert all(abs(v-F(c))<=F(r)/2 for v,c,r in zip(point_value,prior['center'],prior['radii']))

    polynomials=[normal_reference_polynomial(x,degree=8) for x in (minus,plus)]
    for x,poly in zip((minus,plus),polynomials):
        sx=[sp.Rational(a.numerator,a.denominator) for a in x]
        independent,powers=normal_odd_cubic(sx[:3],sx[3:6],sx[6],sx[7])
        assert all(poly[p]==F(v) for p,v in zip(powers,independent))
        assert all(sum(p)%2==1 for p in poly)
    differences={p:polynomials[1].get(p,F(0))-polynomials[0].get(p,F(0))
                 for p in polynomials[0].keys()|polynomials[1].keys()}
    degree_l1=tuple(sum((abs(v) for p,v in differences.items() if sum(p)==degree),F(0))
                    for degree in range(9))
    assert degree_l1[1]==0
    cases=[]
    for epsilon,simple_noise in zip((F(1,16),F(1,8),F(1,4),F(1,2),F(1)),
            (F(2,10**9),F(16,10**9),F(13,10**8),F(11,10**7),F(9,10**6))):
        polynomial_bound=sum((a*epsilon**degree for degree,a in enumerate(degree_l1)),F(0))
        tail=higher_order_tail_box(centers,radii,epsilon,degree=8)
        remainder_difference=tuple(sum((g*d for g,d in zip(row,delta)),F(0))
                                  for row in tail['remainder_shape_derivative_abs_bound'])
        position_difference=tuple(polynomial_bound+r for r in remainder_difference)
        midpoint_noise=max(position_difference)/2
        assert midpoint_noise<simple_noise<=F(1,100000)
        assert min(tail['physical_margins'].values())>0
        cases.append(dict(epsilon=epsilon,exact_polynomial_difference_bound=polynomial_bound,
            remainder_difference_bound_by_axis=remainder_difference,
            exact_optical_difference_upper_by_axis=position_difference,
            common_midpoint_record_noise_upper=midpoint_noise,
            simple_ambiguity_noise_allowance=simple_noise,
            native_distance_difference=2*half_separation,
            worst_case_distance_error_lower=half_separation,
            requested_native_accuracy=F(1,1000),
            requested_native_accuracy_impossible_at_supplied_noise=True,
            physical_branch_margins=tail['physical_margins'],
            tail_enclosure=tail))
    # Preserve the simpler cubic-plus-R4 proof at the main useful wedge scale.
    r4=higher_order_tail_box(centers,radii,F(1,16),degree=4)
    r4_difference=max(sum((g*d for g,d in zip(row,delta)),F(0))
                      for row in r4['remainder_shape_derivative_abs_bound'])
    cubic_bound=degree_l1[3]*F(1,16)**3
    paths=(Path(__file__),ROOT/'risley_lattice/constructive_preseed_release.py',
           ROOT/'risley_lattice/constructive_tail_bounds.py',source,
           ROOT/'experiments/cubic_coefficient_rank_control.py')
    report=dict(scope='Deterministic accuracy-to-generating-hardware obstruction, not failure of compatible reconstruction',
        shape_order=['alpha1','alpha2','alpha3','n1','n2','n3','d','g','px','py','sigma_x','sigma_y'],
        exact_generating_shape_minus=minus,exact_generating_shape_plus=plus,
        exact_linear_coefficients_both=linear,
        exact_degree_l1_coefficient_differences=degree_l1,
        exact_polynomial_coefficient_differences=[dict(power=p,value=v) for p,v in sorted(differences.items())],
        outward_binary_segment_box=dict(center=centers,radii=radii),
        both_generators_inside_declared_half_hardware_box=True,
        rotor_scope='Any common rotor speeds and phases; all independent rotor states in[-1,1]^3',
        native_record_scope='All native200 observations, and indeed all times on the same transmitted branch',
        construction='Formal common record y=(F(theta_minus)+F(theta_plus))/2; it is not evaluated',
        cubic_plus_R4_at_epsilon_1_16=dict(cubic=cubic_bound,remainder=r4_difference,
                                         per_axis_total=cubic_bound+r4_difference),
        cases=cases,compatibility_solver_impossibility_claim=False,global_uniqueness_claim=False,
        statistical_assumptions=False,optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output=ROOT/'experiments/results/constructive_release_2026_09_22/ambiguity.json'
    output.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(output),distance_gap=float(2*half_separation),
        cubic_plus_R4=float(cubic_bound+r4_difference),cases=[dict(
            epsilon=float(c['epsilon']),midpoint_noise=float(c['common_midpoint_record_noise_upper']),
            simple_noise=float(c['simple_ambiguity_noise_allowance']),
            minimum_branch_margin=min(c['physical_branch_margins'].values())) for c in cases]),indent=2))


if __name__=='__main__':main()
