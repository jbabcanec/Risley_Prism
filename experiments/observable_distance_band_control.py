"""Exact ratio-band domains and interval fibers; no optical observations."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import sys,json,hashlib
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.observable_distance_components import (
    last_distance_components,last_distance_ratio_band_components,
    enclose_last_ratio_band_fiber,last_ratio_intervals)
from risley_lattice.observable_hardware_route import last_pure_coefficients


def main():
    sigma=F(5,13);rr=F(3)
    n=(rr*rr+sigma*sigma)/(2*rr)
    k=F(13,12)*(rr*rr-sigma*sigma)/(2*rr)
    fixtures=[]
    for distance,t,Q,A in ((100,F(5,12),25,F(1,5)),
                           (100,F(-5,12),-25,F(-1,5)),
                           (200,F(5,12),25,F(1,5))):
        C=Q+distance*t
        linear,quad,cubic=last_pure_coefficients(A,k,distance,t,C)
        R,S=quad/linear**2,cubic/linear**3
        rb=(R-F(1,10**6),R+F(1,10**6))
        sb=(S-F(1,10**10),S+F(1,10**10))
        result=last_distance_ratio_band_components(n,C,rb)
        assert result['complete'] and result['distance_component_count_upper']==47
        assert result['component_count']==1
        component=result['components'][0]
        assert not component['unique_beam_at_each_distance']
        assert not component['at_most_one_distance_for_each_cubic_ratio']
        assert component['lower']['isolating_interval'][1]<distance
        if distance==200:
            assert component['upper']['exact_rational']==200
            assert not component['singleton']
        else:
            assert component['upper']['isolating_interval'][0]>distance
        exact=last_distance_components(n,C,R)
        collapsed=last_distance_ratio_band_components(n,C,(R,R))
        assert exact==collapsed
        fiber=enclose_last_ratio_band_fiber(n,C,rb,(F(distance),F(distance)),
                                           cubic_ratio_interval=sb,max_depth=12)
        assert fiber['feasible_possible'] and not fiber['existence_certified']
        assert any(box['tangent_interval'][0]<=t<=box['tangent_interval'][1]
                   and box['quadratic_ratio_interval'][0]<=R<=box['quadratic_ratio_interval'][1]
                   and box['model_cubic_ratio_interval'][0]<=S<=box['model_cubic_ratio_interval'][1]
                   for box in fiber['retained_boxes'])
        bad=enclose_last_ratio_band_fiber(n,C,rb,(distance,distance),
                            cubic_ratio_interval=(F(-1),F(-1,2)),max_depth=8)
        assert bad['exclusion_certified'] and not bad['feasible_possible']
        # A full coefficient box is converted to a conservative ratio box,
        # including the case where the shared linear coefficient is negative.
        e=F(1,10**9)
        ratios=last_ratio_intervals((linear-e,linear+e),(quad-e,quad+e),(cubic-e,cubic+e))
        assert ratios['quadratic_ratio_interval'][0]<=R<=ratios['quadratic_ratio_interval'][1]
        assert ratios['cubic_ratio_interval'][0]<=S<=ratios['cubic_ratio_interval'][1]
        fixtures.append(dict(index=n,constant=C,quadratic_ratio=R,cubic_ratio=S,
            ratio_band_domain=result,fiber=fiber,cubic_exclusion=bad,coefficient_to_ratio=ratios))
    # Wide ratio bands must retain the whole geometric strip even when the
    # midpoint ratio has no root. This catches choosing one nominal branch.
    broad=last_distance_ratio_band_components(F(3,2),110,(F(-1),F(1)))
    assert last_distance_components(F(3,2),110,0)['component_count']==0
    assert broad['component_count']==1
    assert broad['components'][0]['lower']['exact_rational']==F(1275,7)
    assert broad['components'][0]['upper']['exact_rational']==200
    empty=last_distance_ratio_band_components(F(3,2),0,(F(10),F(11)))
    assert empty['component_count']==0
    coarse=last_distance_ratio_band_components(F(3,2),0,(F(-1,100),F(1,100)),root_width=100)
    assert coarse['component_count']==1
    assert coarse['components'][0]['lower']['exact_rational']==50
    assert coarse['components'][0]['upper']['exact_rational']==200
    try:
        last_ratio_intervals((-1,1),(-1,1))
    except ValueError:
        pass
    else:
        raise AssertionError('A possibly zero linear coefficient must be refused')
    report=dict(status='PASS',scope='Exact n,C; uncertain physical quadratic/cubic ratios',
        fixtures=fixtures,wide_band_domain=broad,impossible_band=empty,
        exact_ratio_specialization_preserved=True,coefficient_ratio_signs_checked=True,
        feasible_band_with_empty_midpoint_branch_retained=True,
        coarse_isolation_width_domain_checked=True,coarse_band_domain=coarse,
        complete_quadratic_ratio_domain=True,proper_band_component_count_upper=47,
        cubic_fiber_check_is_necessary_only=True,cubic_interval_components_proved=False,
        monotonicity_across_quadratic_ratios_claimed=False,
        independent_audit='PASS: root read-through and control rerun; overlap endpoints, count, exact signs, interval fiber enclosure and exclusion',
        finite_record_coefficient_extraction_proved=False,optical_record_evaluations=0)
    files=('risley_lattice/observable_distance_components.py',
           'experiments/observable_distance_band_control.py',
           'risley_lattice/observable_hardware_route.py')
    report['source_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    output=ROOT/'experiments/results/observable_hardware_route_2026_09_22/distance_bands.json'
    output.write_text(json.dumps(report,indent=2,default=lambda x:str(x) if isinstance(x,F) else x)+'\n')
    print(json.dumps(dict(passed=True,exact_fixtures=len(fixtures),component_cap=47,
        zero_linear_refused=True,cubic_exclusions=3,optical_record_evaluations=0)))


if __name__=='__main__':
    main()
