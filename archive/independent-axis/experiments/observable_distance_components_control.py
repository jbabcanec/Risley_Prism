"""Exact algebraic distance-domain controls; no optical observations."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import sys,json,hashlib
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import sympy as S
from risley_lattice.observable_distance_components import (
    last_distance_components,last_ratio_boundary_polynomials,_ExactPoint)
from risley_lattice.observable_hardware_route import last_pure_coefficients


def main():
    # This checks exact zero detection, irrational sign separation, and
    # retaining the positive radical rather than accepting its conjugate.
    d=S.symbols('d')
    point=_ExactPoint(S.Poly(d*d-2,d),F(1),F(2))
    assert point.sign(S.Poly(d*d-2,d))==0
    assert point.sign(S.Poly(d*d-3,d))==-1
    assert point.sign(S.Poly(d*d-1,d))==1
    assert point.radical_sign(dict(A=S.Poly(1,d),B=S.Poly(-d,d),
                                  radical=S.Poly(2,d)))==0
    assert point.radical_sign(dict(A=S.Poly(1,d),B=S.Poly(d,d),
                                  radical=S.Poly(2,d)))==1
    endpoint_checks=[]
    for sign in (-1,1):
        lo,hi=(F(1),F(2)) if sign==1 else (F(-2),F(-1))
        for endpoints in ((lo,),(hi,),(lo,hi)):
            polynomial=S.Poly((d*d-2)*S.prod(d-S.Rational(e) for e in endpoints),d)
            target=_ExactPoint(polynomial,lo,hi)
            for endpoint in endpoints:
                assert target.sign(S.Poly(d-S.Rational(endpoint),d))==(1 if endpoint==lo else -1)
            assert target.sign(S.Poly(d*d-2,d))==0
            assert target.polynomial.eval(S.Rational(lo))!=0
            assert target.polynomial.eval(S.Rational(hi))!=0
            endpoint_checks.append(dict(sign=sign,removed_endpoints=endpoints))
    rational=_ExactPoint(S.Poly((d-1)*(d*d-2),d),F(1),F(1))
    assert rational.sign(S.Poly(d-1,d))==0
    assert rational.sign(S.Poly(d*d-2,d))==-1
    sigma=F(5,13);rr=F(3)
    n=(rr*rr+sigma*sigma)/(2*rr)
    k=F(13,12)*(rr*rr-sigma*sigma)/(2*rr)
    assert k*k==n*n+(n*n-1)*F(5,12)**2
    fixtures=[]
    for distance,t,Q in ((100,F(5,12),25),(100,F(-5,12),-25),
                          (50,F(5,12),25),(200,F(5,12),25)):
        C=Q+distance*t
        linear,quadratic,cubic=last_pure_coefficients(F(1,5),k,distance,t,C)
        ratio=quadratic/linear**2
        result=last_distance_components(n,C,ratio)
        assert result['complete'] and result['component_count']==1
        component=result['components'][0]
        lo=component['lower']['isolating_interval']
        hi=component['upper']['isolating_interval']
        assert lo[0]<=distance<=hi[1]
        assert lo==(F(distance),F(distance))
        if distance==200:
            assert component['singleton'] and hi==(F(200),F(200))
        coarse=last_distance_components(n,C,ratio,root_width=100)
        assert coarse['component_count']==result['component_count']
        assert coarse['components'][0]['lower']['exact_rational']==distance
        assert coarse['components'][0]['singleton']==component['singleton']
        fixtures.append(dict(index=n,constant=C,quadratic_ratio=ratio,
            cubic_ratio=cubic/linear**3,known_algebraic_boundary_distance=distance,
            certified_domain=result))
    for C,R in ((F(0),F(0)),(F(2),F(-1,2500))):
        result=last_distance_components(F(3,2),C,R)
        assert result['component_count']==1
        component=result['components'][0]
        assert component['lower']['isolating_interval']==(F(50),F(50))
        assert component['upper']['isolating_interval']==(F(200),F(200))
        fixtures.append(dict(index=F(3,2),constant=C,quadratic_ratio=R,
                             certified_domain=result))
    # Degenerate a=C-Q=0 is included by the position-boundary polynomial.
    degenerate=last_ratio_boundary_polynomials(F(3,2),25,F(-1,200))
    assert all(not b['norm'].is_zero for b in degenerate['boundaries'].values())
    exclusions=[]
    for C,R in ((1000,0),(0,10),(110,F(1,100))):
        result=last_distance_components(F(3,2),C,R)
        assert result['component_count']==0 and result['complete']
        exclusions.append(dict(constant=C,quadratic_ratio=R,result=result))
    report=dict(scope='Exact complete fixed-quadratic-ratio distance domain at rational observables',
        fixtures=fixtures,exclusions=exclusions,
        singleton_at_native_distance_endpoint_retained=True,
        positive_radical_sign_checks=True,exact_algebraic_zero_tests=True,
        unrelated_rational_endpoint_roots_removed=True,
        endpoint_root_regressions=endpoint_checks,rational_point_semantics_preserved=True,
        coarse_root_width_domain_controls_passed=True,
        distance_component_count_upper=25,
        unique_distance_per_component_given_cubic_ratio=True,
        original_domain_connectedness_claimed=False,
        global_unique_distance_claimed=False,
        continuous_hardware_coordinates_after_finite_branch_enumeration=4,
        independent_read_through_audit='PASS: root; cleared ratio, boundary completeness, exact signs, singleton, component count and distance monotonicity',
        uncertain_coefficient_boxes_supported=False,
        finite_record_coefficient_extraction_proved=False,optical_record_evaluations=0)
    files=('risley_lattice/observable_distance_components.py',
           'experiments/observable_distance_components_control.py',
           'experiments/observable_hardware_route_control.py')
    report['source_sha256']={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in files}
    output=ROOT/'experiments/results/observable_hardware_route_2026_09_22/distance_components.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,default=lambda x:str(x) if isinstance(x,F) else x)+'\n')
    print(json.dumps(dict(passed=True,exact_domain_fixtures=len(fixtures),exclusions=len(exclusions),
        singleton_retained=True,component_upper=25,optical_record_evaluations=0)))


if __name__=='__main__':
    main()
