"""Generic exact controls of corner-slope selection; no optical data or DAGs."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import corner_profile_perspective_v14_2026_09_27 as kernel


def fixture():
    """One row of an abstract33-row stable record, all13 outer inputs active."""
    r=F(1,65536)
    outer=((-r,r),)*11+((50-r,50+r),(5-r,5+r))
    inner=((-1,1),)*5
    context=dict(outer_box=outer,inner_box=inner,anchor_outer=(0,)*11+(50,5),
        anchor_inner=(0,)*5,anchor_distance=50,sign_margin=F(1,8),
        anchor_residual=F(1,64),outer_variation=13*r,allowance=F(1,1000),
        source_tag='abstract33-row stable affine record; not optics')
    affine=outer[-2:]+inner[3:]
    records=[]
    for bits in kernel.BITS:
        d,g,px,py=(pair[bit] for pair,bit in zip(affine,bits))
        base=F(1,64)+(d-50)+(g-5)+F(px+py,64)
        records.append(dict(corner_bits=bits,base_value_interval=(base-11*r,base+11*r),
            base_gradient_intervals=((F(1,64),F(1,64)),)*3,
            half_second_remainder_interval=(0,0)))
    return kernel.corner_profile_problem(context,affine,(0,0,0),records)


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False
    p=fixture()
    check('sixteen corners retain the original four-affine box',len(p['records'])==16)
    slopes=(F(1,64),)*5
    c=kernel.certify_common_slopes(p,slopes)
    check('known common slopes recover original exact intercept',c['common_intercept']==F(1011,65536))
    check('perspective norm uses joint source infinity norm dual',c['scale']==F(3,4))
    check('positive whole-domain feedback obtained',c['profile_lower']==F(499,65536))
    check('full weighted norm saturated',c['perspective_lower']==c['feedback']['feedback_lower'])
    check('original coordinate box alone has negative lower bound',c['feedback']['original_box_lower']<0)
    check('fresh exact replay',kernel.verify_perspective(p,c))
    zero=kernel.certify_common_slopes(p,(0,)*5)
    check('zero-slope baseline is inconclusive',zero['profile_lower']==0)
    proposal=kernel.propose_common_slopes(p)
    optimized=proposal['certificate']
    check('numerical slopes undergo exact reconstruction and replay',kernel.verify_perspective(p,optimized))
    check('proposal improves the zero-slope bound',optimized['profile_lower']>=c['profile_lower']>0)
    check('optimizer status is not an exact optimality assertion',proposal['exact_optimality_proved'] is False)
    lp=kernel.perspective_lp(p)
    point=(c['scale'],)+c['scaled_slopes']+(c['scaled_intercept'],)+tuple(
        e for corner in c['corner_bounds'] for e in corner['slope_error_lower'])
    check('exact LP has55 variables and218 inequalities',len(point)==55 and len(lp['rows'])==218)
    check('reconstructed point satisfies every exact LP inequality',
          all(sum(a*x for a,x in zip(row,point))<=rhs for row,rhs in zip(lp['rows'],lp['rhs'])))
    check('exact linear objective equals feedback perspective',
          sum(a*x for a,x in zip(lp['objective'],point))+lp['objective_constant']==c['perspective_lower'])
    loose=kernel.certify_perspective(p,F(1,2),tuple(a/2 for a in slopes))
    check('nonsaturated perspective remains a safe lower bound',
          loose['perspective_lower']<=loose['profile_lower']==c['profile_lower'])

    # Independently evaluate the abstract f at729 points, including varying
    # outer coordinates. This is not a physical forward model or record.
    comparisons=0
    r=F(1,65536)
    for sign,A1,A2,A3,px,py in product((-1,0,1),repeat=6):
        actual=F(1,64)+13*r*sign+F(A1+A2+A3+px+py,64)
        lower=c['common_intercept']+sum(a*x for a,x in zip(c['common_slopes'],(A1,A2,A3,px,py)))
        assert actual>=lower
        comparisons+=1
    check('729 independent abstract function comparisons',comparisons==729)
    # Sign rows make the stated anchor modulus an actual generic premise.
    normals=[tuple(F(3,64)*s for s in signs)+tuple(F(3,8)*(s if j==axis else 0) for j in (0,1))
             for signs in product((-1,1),repeat=3) for axis in (0,1) for s in (-1,1)]
    check('abstract sign block supplies32 rows',len(normals)==32)
    X=(F(1,3),-F(2,3),F(1,7),F(2,5),-F(1,4))
    norm=sum(abs(x) for x in X[:3])/8+max(abs(x) for x in X[3:])
    check('abstract full record realizes claimed weighted inverse norm',
          max(sum(a*x for a,x in zip(row,X)) for row in normals)==F(3,8)*norm)
    check('anchor and full13 transport allowances are honest for fixture',
          p['context']['anchor_residual']==F(1,64) and p['context']['outer_variation']==13*r)
    # Gradient uncertainty keeps the same whole-box support mechanism.
    changed=deepcopy(p['records'])
    for rec in changed:
        rec['base_gradient_intervals']=((F(1,128),F(3,128)),)*3
    uncertain=kernel.corner_profile_problem(p['context'],p['affine_box'],p['wedge_anchor'],changed)
    u=kernel.certify_common_slopes(uncertain,slopes)
    check('uncertain gradient lowers bound by signed displacement support',
          u['common_intercept']==c['common_intercept']-F(3,128))

    for scale,v in ((0,(0,)*5),(1,(1,)*5),(True,(0,)*5)):
        check('invalid or norm-infeasible perspective refused '+str(scale),
              refuses(lambda:kernel.certify_perspective(p,scale,v)))
    for field,value in (('scaled_intercept',F(100)),('profile_lower',F(1)),
                        ('all16_corner_algebra_checked',1),('common_slopes',(0,)*5)):
        bad=deepcopy(c);bad[field]=value
        check('forged certificate refused '+field,not kernel.verify_perspective(p,bad))
    bad=deepcopy(p);bad['enclosure_provenance_verified']=True
    check('self-asserted enclosure provenance refused',not kernel.verify_perspective(bad,c))
    missing=p['records'][:-1]
    check('missing corner refused',refuses(lambda:kernel.corner_profile_problem(p['context'],p['affine_box'],p['wedge_anchor'],missing)))
    reordered=list(p['records']);reordered[0],reordered[1]=reordered[1],reordered[0]
    check('reordered or duplicated corner refused',refuses(lambda:kernel.corner_profile_problem(p['context'],p['affine_box'],p['wedge_anchor'],reordered)))
    mismatched=list(p['affine_box']);mismatched[2]=(-2,2)
    check('changed original source domain refused',refuses(lambda:kernel.corner_profile_problem(p['context'],mismatched,p['wedge_anchor'],p['records'])))
    check('optical provenance and remaining premises stay conditional',
          not c['enclosure_provenance_verified'] and not c['anchor_sign_transport_premises_verified']
          and not c['unconditional_optical_exclusion_proved'])

    paths=('risley_lattice/corner_profile_perspective_v14_2026_09_27.py',
        'experiments/corner_profile_perspective_control_2026_09_27.py',
        'paper/CORNER_PROFILE_PERSPECTIVE_V14_2026_09_27.md',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'risley_lattice/seven_degree_outer_profile_v12_2026_09_27.py',
        'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        exact_generic_comparisons=comparisons,lp_variables=55,lp_inequalities=218,
        baseline_profile_lower='0',verified_proposal_profile_lower=str(optimized['profile_lower']),
        exact_optimality_proved=False,optical_numerical_evaluations=0,
        observations_instantiated=0,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/corner_profile_perspective_control.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),profile_lower=str(optimized['profile_lower']))))


if __name__=='__main__':main()
