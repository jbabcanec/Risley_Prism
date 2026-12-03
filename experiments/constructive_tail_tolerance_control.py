"""Exact coefficient identities and uniform interval optical-tail bounds.

No scan is generated, no optical observations are read or fitted, and no
archived input is used. The optical calculations are Taylor coefficient and
derivative enclosures over parameter and rotor-state boxes.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'

import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risley_lattice.constructive_tail_bounds import (_Series, _axis_series,
                                                      optical_taylor_tail_box, timestamp_error_bound)
from risley_lattice.ivx import IvDual, ilo, ihi
from cubic_coefficient_rank_control import normal_odd_cubic


def _interval_rational(value, K, parameter=None):
    value=sp.Rational(value)
    midpoint=float(value)
    # One positive ulp encloses conversion of these finite normal rationals.
    radius=abs(float(np.spacing(midpoint))) if value else 0.
    return (IvDual.const(midpoint,K,radius) if parameter is None
            else IvDual.param(midpoint,radius,parameter,K))


def _contains(midpoint,radius,exact):
    # Compare exact rational interval endpoints; float rounding is not a test
    # oracle for the exact coefficient being enclosed.
    lower=sp.Rational(float(ilo(np.asarray(midpoint),np.asarray(radius))))
    upper=sp.Rational(float(ihi(np.asarray(midpoint),np.asarray(radius))))
    return lower<=exact<=upper


def _origin_series(values,rotor_values,*,rotor_derivatives=False):
    K=15 if rotor_derivatives else 12
    params=[_interval_rational(v,K,i) for i,v in enumerate(values)]
    tau=_Series([IvDual.const(0.,K),IvDual.const(1.,K)]+[IvDual.const(0.,K) for _ in range(4)])
    rotors=[_interval_rational(v,K,12+i if rotor_derivatives else None)
            for i,v in enumerate(rotor_values)]
    return _axis_series(params,tau,rotors,0,{}),params


def main():
    # Independent algebra underlying the cancellation-preserving Snell update.
    air,sine,vertical,n,R=sp.symbols('air sine vertical n R')
    cosine=sp.symbols('cosine')
    q=air*cosine+vertical*sine
    T=vertical*cosine-air*sine
    assert sp.expand(T*T+q*q-(air*air+vertical*vertical)*(sine*sine+cosine*cosine))==0
    assert sp.expand(q*cosine-R*sine-air*(cosine*cosine+sine*sine)-sine*(T-R))==0

    # Single active last prism: independent direct sine/cosine quotient series.
    s,index=sp.symbols('s index')
    tangent=(index*s*sp.sqrt(1-s*s)-s*sp.sqrt(1-index*index*s*s))/(index*s*s+sp.sqrt(1-s*s)*sp.sqrt(1-index*index*s*s))
    series=sp.series(tangent,s,0,6).removeO().expand()
    assert sp.factor(series.coeff(s,5)-(index-1)*(3*index**4-5*index**3+7*index**2-5*index+3)/8)==0
    values=[0,0,sp.Rational(1,8),sp.Rational(7,5),sp.Rational(3,2),sp.Rational(8,5),100,6,0,0,0,0]
    u=[0,0,sp.Rational(3,5)]
    computed,_=_origin_series(values,u,rotor_derivatives=True)
    A,ng,d=sp.symbols('A ng d')
    checked=0
    rotor_checked=0
    for degree in (1,3,5):
        exact=d*(A*u[2])**degree*series.coeff(s,degree).subs(index,ng)
        substitution={A:values[2],ng:values[5],d:values[6]}
        assert _contains(computed.c[degree].vm[0],computed.c[degree].vr[0],exact.subs(substitution))
        checked+=1
        rotor_exact=(degree*exact/u[2]).subs(substitution)
        assert _contains(computed.c[degree].gm[14,0],computed.c[degree].gr[14,0],rotor_exact)
        rotor_checked+=1
        for parameter,symbol in ((2,A),(5,ng),(6,d)):
            derivative=sp.diff(exact,symbol).subs(substitution)
            assert _contains(computed.c[degree].gm[parameter,0],computed.c[degree].gr[parameter,0],derivative)
            checked+=1

    # Mixed three-prism linear/cubic coefficients from independent recurrence.
    values[:3]=[sp.Rational(1,10),sp.Rational(1,8),-sp.Rational(1,12)]
    u=[sp.Rational(2,3),-sp.Rational(3,5),sp.Rational(1,4)]
    computed,_=_origin_series(values,u,rotor_derivatives=True)
    coeff,powers=normal_odd_cubic(values[:3],values[3:6],sp.Rational(values[6]),sp.Rational(values[7]))
    for degree in (1,3):
        exact=sum(c*sp.prod(x**p for x,p in zip(u,power)) for c,power in zip(coeff,powers) if sum(power)==degree)
        assert _contains(computed.c[degree].vm[0],computed.c[degree].vr[0],exact)
        checked+=1
        for j in range(3):
            derivative=sum(c*power[j]*sp.prod(x**(p-int(i==j)) for i,(x,p) in enumerate(zip(u,power)))
                           for c,power in zip(coeff,powers) if sum(power)==degree and power[j]>0)
            assert _contains(computed.c[degree].gm[12+j,0],computed.c[degree].gr[12+j,0],derivative)
            rotor_checked+=1

    center=np.array([float(v) for v in values])
    radii=np.array([1e-6]*6+[.001,.001,.001,.001,1e-6,1e-6])
    refused=False
    try:
        optical_taylor_tail_box(center,radii,np.nextafter(0.,1.))
    except ValueError:
        refused=True
    assert refused
    cases=[]
    for epsilon in (1.,.5,.25,.125,.0625):
        bound=optical_taylor_tail_box(center,radii,epsilon)
        assert min(bound['physical_margins'].values())>0
        bound['timestamp_1ns_transfer']=timestamp_error_bound(bound,[3.101,1.201,.101],1e-9)
        cases.append({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in bound.items()})
    assert all(cases[i]['fourth_order_remainder_abs_bound'][0]>cases[i+1]['fourth_order_remainder_abs_bound'][0] for i in range(4))
    payload=dict(scope='Certified Taylor coefficient/remainder envelopes, not sampled optical recovery',
                 exact_algebraic_snell_identities=True,independent_exact_coefficient_and_derivative_checks=checked,
                 independent_exact_rotor_derivative_checks=rotor_checked,
                 subnormal_scale_refused=True,
                 parameter_order=['alpha1','alpha2','alpha3','n1','n2','n3','d','g','px','py','sigma_x','sigma_y'],
                 normal_center_is_not_calibration=True,positive_box_radii_include_all_shape_unknowns=True,
                 remainder_theorem='|F_epsilon-sum(j<=4)epsilon^j C_j|<=epsilon^5 sup_tau|F^(5)(tau)/5!|; same for twelve shape derivatives',
                 cases=cases,full_defect_contraction_certified=False,optical_observation_record_evaluated=False)
    output=Path(__file__).resolve().parent/'results'/'constructive_tolerances_2026_09_22'/'tail.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(exact_checks=checked,cases=[dict(epsilon=c['epsilon'],tail=c['fourth_order_remainder_abs_bound'][0],M5=c['fifth_coefficient_abs_bound'][0]) for c in cases],output=str(output)),indent=2))


if __name__=='__main__':
    main()
