"""Exact generic nonoptical controls of joint row and common-slope proposals."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import joint_corner_weights_v15_2026_09_27 as kernel


def opposite_fixture():
    """Two selected rows of a34-row abstract stable record; all13 outer active."""
    r=F(1,65536);b=F(1,64)
    outer=((-r,r),)*11+((50-r,50+r),(5-r,5+r));inner=((-1,1),)*5
    context=dict(outer_box=outer,inner_box=inner,anchor_outer=(0,)*11+(50,5),
        anchor_inner=(0,)*5,anchor_distance=50,sign_margin=F(1,8),
        anchor_residual=b,outer_variation=13*r,allowance=F(1,1000),
        source_tag='abstract34-row stable record; no optical interpretation')
    affine=outer[-2:]+inner[3:];rows=[]
    for sign in (1,-1):
        records=[]
        for bits in kernel.BITS:
            d,g,px,py=(pair[bit] for pair,bit in zip(affine,bits))
            base=b+sign*((d-50)+(g-5)+F(px+py,64))
            records.append(dict(corner_bits=bits,base_value_interval=(base-11*r,base+11*r),
                base_gradient_intervals=((F(sign,64),F(sign,64)),)*3,
                half_second_remainder_interval=(0,0)))
        rows.append(('plus' if sign==1 else 'minus',records))
    return kernel.joint_corner_problem(context,affine,(0,0,0),rows)


def cancellation_fixture():
    """Rows h²+p+1,h²+p-1. The other32 abstract rows supply the inverse norm."""
    outer=((-1,1),)+((0,0),)*10+((50,200),(2,15))
    inner=((-1,1),)*3+((-5,5),)*2
    context=dict(outer_box=outer,inner_box=inner,anchor_outer=(0,)*11+(50,2),
        anchor_inner=(0,)*5,anchor_distance=50,sign_margin=F(1,8),
        anchor_residual=1,outer_variation=1,allowance=F(1,10),
        source_tag='abstract h-squared cancellation with32 stable sign rows')
    affine=outer[-2:]+inner[3:];rows=[]
    for sign in (1,-1):
        records=[]
        for bits in kernel.BITS:
            px=affine[2][bits[2]]
            records.append(dict(corner_bits=bits,base_value_interval=(px+sign,px+sign+1),
                base_gradient_intervals=((0,0),)*3,half_second_remainder_interval=(0,0)))
        rows.append(('r1' if sign==1 else 'r2',records))
    return kernel.joint_corner_problem(context,affine,(0,0,0),rows)


def exact_lp_point(p,certificate):
    q=certificate['perspective_certificate'];weights=certificate['proposal']['row_weights']
    return ((q['scale'],)+q['scaled_slopes']+(q['scaled_intercept'],)+
        tuple(e for corner in q['corner_bounds'] for e in corner['slope_error_lower'])+
        tuple(q['scale']*max(w,0) for w in weights)+
        tuple(q['scale']*max(-w,0) for w in weights))


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False
    p=opposite_fixture();slopes=(F(1,64),)*5
    one=kernel.certify_row_combination(p,(1,0),slopes)
    check('single unit row recovers frozen v14 bound',one['profile_lower']==F(499,65536))
    c=kernel.certify_row_combination(p,(F(1,2),F(1,2)),(0,)*5)
    check('joint weights improve exact rowwise lower',c['profile_lower']==F(1013,65536))
    check('bound still records unremoved outer interval dependency',c['profile_lower']<F(1,64))
    check('fresh typed exact replay succeeds',kernel.verify_row_combination(p,c))
    proposed=kernel.propose_joint_weights(p)
    check('automatic proposal is replayable',kernel.verify_row_combination(p,proposed['certificate']))
    check('joint LP finds improvement over single row',proposed['certificate']['profile_lower']>one['profile_lower'])
    check('proposal carries exactly three trusted-input fields',set(proposed['proposal'])=={'row_ids','row_weights','common_slopes'})
    lp=kernel.joint_perspective_lp(p)
    check('two-row LP has59 variables and219 inequalities',len(lp['objective'])==59 and len(lp['rows'])==219)
    for label,cert in (('single',one),('joint',c),('automatic',proposed['certificate'])):
        point=exact_lp_point(p,cert)
        check(label+' exact point obeys all inequalities',all(sum(a*x for a,x in zip(row,point))<=b for row,b in zip(lp['rows'],lp['rhs'])))
        check(label+' exact point obeys all variable bounds',all((lo is None or x>=lo) and (hi is None or x<=hi) for x,(lo,hi) in zip(point,lp['bounds'])))
        check(label+' exact objective matches replay',sum(a*x for a,x in zip(lp['objective'],point))+lp['objective_constant']==cert['perspective_certificate']['perspective_lower'])
    q=cancellation_fixture();d=kernel.certify_row_combination(q,(F(1,2),-F(1,2)),(0,)*5)
    check('signed row interval combination gives honest half-unit bound',d['profile_lower']==F(1,2))
    automatic=kernel.propose_joint_weights(q)
    check('LP discovers opposite signed cancellation proposal',automatic['proposal']['row_weights']==(F(1,2),-F(1,2)))
    check('automatic bound does not claim exact cross-row cancellation',automatic['certificate']['profile_lower']==F(1,2))
    check('both selected rows alone fail whole-box zero-slope bound',
          all(kernel.certify_row_combination(q,w,(0,)*5)['profile_lower']==0 for w in ((1,0),(0,1))))
    lpq=kernel.joint_perspective_lp(q);point=exact_lp_point(q,d)
    check('negative weights use opposite interval endpoints in exact LP',all(sum(a*x for a,x in zip(row,point))<=b for row,b in zip(lpq['rows'],lpq['rhs'])))
    comparisons=0
    for sign,A1,A2,A3,px,py in product((-1,0,1),repeat=6):
        b=F(1,64);v=13*F(sign,65536)+F(A1+A2+A3+px+py,64)
        actual_rows=(b+v,b-v)
        assert sum(w*x for w,x in zip(c['proposal']['row_weights'],actual_rows))>=c['profile_lower']
        h=F(sign);source=F(5*px)
        actual=(h*h+source+1,h*h+source-1)
        assert sum(w*x for w,x in zip(d['proposal']['row_weights'],actual))==1>d['profile_lower']
        comparisons+=1
    check('729 independent comparisons for each generic family',comparisons==729)
    normals=[tuple(F(3,64)*s for s in signs)+tuple(F(3,8)*(s if j==axis else 0) for j in (0,1))
        for signs in product((-1,1),repeat=3) for axis in (0,1) for s in (-1,1)]
    X=(F(1,3),-F(2,3),F(1,7),F(2,5),-F(1,4))
    norm=sum(abs(x) for x in X[:3])/8+max(abs(x) for x in X[3:])
    check('32 supplementary generic rows realize inverse modulus',len(normals)==32 and max(sum(a*x for a,x in zip(row,X)) for row in normals)==F(3,8)*norm)
    check('abstract anchor and transport premises hold symbolically',p['context']['anchor_residual']==F(1,64) and p['context']['outer_variation']==F(13,65536) and q['context']['anchor_residual']==q['context']['outer_variation']==1)
    for weights in ((1,1),(True,0),(0.5,0.5),(1,),(F(3,4),-F(3,4))):
        check('invalid weights refused '+str(weights),refuses(lambda:kernel.certify_row_combination(p,weights,(0,)*5)))
    for field,value in (('profile_lower',1),('row_weight_l1',True),('enclosure_provenance_verified',True)):
        bad=deepcopy(c);bad[field]=value
        check('forged proof refused '+field,not kernel.verify_row_combination(p,bad))
    bad=deepcopy(c);bad['proposal']['row_ids']=('minus','plus')
    check('changed ordered row IDs refused',not kernel.verify_row_combination(p,bad))
    bad=deepcopy(p);bad['inner_box']=((-2,2),)*5
    check('extra self-declared domain field refused',not kernel.verify_row_combination(bad,c))
    bad=deepcopy(p);bad['context']['inner_box']=((-2,2),)*3+p['context']['inner_box'][3:]
    check('changed original wedge box refuses prior proof',not kernel.verify_row_combination(bad,c))
    bad=deepcopy(p);bad['row_records']=(bad['row_records'][0][:-1],bad['row_records'][1])
    check('missing one raw corner refused',not kernel.verify_row_combination(bad,c))
    bad=deepcopy(p);bad['row_ids']=('plus','plus')
    check('duplicate row IDs refused',not kernel.verify_row_combination(bad,c))
    # Optimizer success, objective and intercept cannot manufacture evidence.
    fake=[0.0]*59;fake[0]=1;fake[6]=1e90;fake[55]=1;fake[58]=1
    with patch('scipy.optimize.linprog',return_value=SimpleNamespace(status=0,x=fake,fun=-1e99)):
        recovered=kernel.propose_joint_weights(q)
    check('rounded or excessive weight norm is normalized',recovered['proposal']['row_weights']==(F(1,2),-F(1,2)))
    check('fabricated optimizer intercept and objective ignored',recovered['certificate']['profile_lower']==F(1,2))
    fake[0]=0
    with patch('scipy.optimize.linprog',return_value=SimpleNamespace(status=0,x=fake)):
        zero=kernel.propose_joint_weights(q)
    check('zero perspective face cannot certify a positive bound',zero['certificate']['profile_lower']==0)
    with patch('scipy.optimize.linprog',side_effect=RuntimeError('generic forced proposal failure')):
        fallback=kernel.propose_joint_weights(q)
    check('solver exception returns verified zero proposal',fallback['certificate']['profile_lower']==0 and kernel.verify_row_combination(q,fallback['certificate']))
    check('no generic certificate upgrades optical or anchor provenance',not c['enclosure_provenance_verified'] and not c['optical_source_binding_verified'] and not c['anchor_sign_transport_premises_verified'] and not c['unconditional_optical_exclusion_proved'])
    paths=('risley_lattice/joint_corner_weights_v15_2026_09_27.py',
        'experiments/joint_corner_weights_v15_control_2026_09_27.py',
        'paper/JOINT_CORNER_WEIGHTS_V15_2026_09_27.md',
        'risley_lattice/corner_profile_perspective_v14_2026_09_27.py',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py',
        'risley_lattice/seven_degree_outer_profile_v12_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        generic_comparisons_per_family=comparisons,lp_variables=59,lp_inequalities=219,
        single_row_lower=str(one['profile_lower']),joint_rowwise_lower=str(c['profile_lower']),
        cancellation_rowwise_lower=str(d['profile_lower']),
        exact_optimality_proved=False,optical_numerical_evaluations=0,observations_instantiated=0,
        full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/joint_corner_weights_v15_control.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),joint_lower=str(c['profile_lower']))))


if __name__=='__main__':main()
