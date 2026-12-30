"""Independent exact generic corner-perspective audit; no optical evaluations."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import corner_profile_perspective_v14_2026_09_27 as k

AUTHOR='risley_lattice/corner_profile_perspective_v14_2026_09_27.py'
NOTE='paper/CORNER_PROFILE_PERSPECTIVE_INDEPENDENT_AUDIT_V14_2026_09_27.md'


def fixture():
    x0=(F(1,8),-F(1,9),F(1,7),F(1,10),-F(1,5))
    inner=((-F(1,3),F(1,2)),(-F(1,4),F(1,3)),(F(1,7),F(1,7)),
           (-F(1,2),F(3,4)),(-1,F(1,3)))
    hbox=tuple((-F(j,10000),F(j,10000)) for j in range(1,12))
    outer=hbox+((2,3),(1,2)); affine=outer[-2:]+inner[3:]
    context=dict(outer_box=outer,inner_box=inner,anchor_outer=(0,)*11+(F(5,2),F(3,2)),
                 anchor_inner=x0,anchor_distance=F(5,2),sign_margin=F(1,2),
                 anchor_residual=10,allowance=F(1,1000),outer_variation=1,
                 source_tag='generic unequal-domain polynomial, not optics')
    slopes=(F(1,7),-F(1,11),F(2,9),F(1,50),-F(1,25))
    dx=tuple((lo-a,hi-a) for (lo,hi),a in zip(inner[:3],x0[:3]))
    hrad=sum(F(j,10000) for j in range(1,12))
    records=[]
    for bits in product((0,1),repeat=4):
        d,g,px,py=tuple(F(pair[b]) for pair,b in zip(affine,bits))
        base=5+d/30+g/20+px/50-py/25+sum(a*x for a,x in zip(slopes[:3],x0[:3]))
        cross=[px*u*v/3 for u in dx[0] for v in dx[1]]
        qlo=-d*max(x*x for x in dx[1])/7+min(cross)
        qhi=g*max(x*x for x in dx[0])/5+max(cross)
        grad=(slopes[0]+px/4,slopes[1],slopes[2])
        records.append(dict(corner_bits=bits,base_value_interval=(base-hrad,base+hrad),
                            base_gradient_intervals=tuple((a,a) for a in grad),
                            half_second_remainder_interval=(qlo,qhi)))
    return k.corner_profile_problem(context,affine,x0[:3],records),slopes


def actual(A,z,h):
    x0=(F(1,8),-F(1,9),F(1,7)); d,g,px,py=z
    delta=tuple(x-y for x,y in zip(A,x0))
    return (5+sum(h)+d/30+g/20+px/50-py/25+A[0]/7-A[1]/11+2*A[2]/9
            +px*delta[0]/4+g*delta[0]**2/5-d*delta[1]**2/7+px*delta[0]*delta[1]/3)


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError):return True
    p,a=fixture(); cert=k.certify_common_slopes(p,a)
    check('nonzero-anchor nonlinear fixture replays',k.verify_perspective(p,cert))
    check('singleton wedge retained in full5/13 split',p['context']['inner_box'][2]==(F(1,7),F(1,7)) and len(p['context']['outer_box'])==13)
    # Independent endpoint derivation, no certificate-provided corner terms.
    constants=[]
    for rec in p['records']:
        c=rec['base_value_interval'][0]+rec['half_second_remainder_interval'][0]
        for j in range(3):
            lo,hi=p['context']['inner_box'][j]; x0=p['wedge_anchor'][j]
            c+=min((g-a[j])*(x-x0) for g in rec['base_gradient_intervals'][j] for x in (lo,hi))
        c-=sum(a[j]*p['wedge_anchor'][j] for j in range(3))
        c-=a[3]*rec['affine_corner'][2]+a[4]*rec['affine_corner'][3]
        constants.append(c)
    check('independent common intercept endpoint formula',min(constants)==cert['common_intercept'])
    comparisons=0
    grids=lambda pair:(pair[0],sum(pair)/2,pair[1])
    for A1,A2,d,g,px,py,hsign in product(*(grids(p['context']['inner_box'][j]) for j in (0,1)),
                                       *(grids(pair) for pair in p['affine_box']),(-1,0,1)):
        A=(A1,A2,F(1,7)); z=(d,g,px,py)
        h=tuple(F(hsign*j,10000) for j in range(1,12))
        lower=cert['common_intercept']+sum(q*x for q,x in zip(a,A+(px,py)))
        assert actual(A,z,h)>=lower
        comparisons+=1
    check('2187 independent nonlinear whole-product comparisons',comparisons==2187)
    # Interpolation uses joint affine dependence, including mixed A/source terms.
    A=(F(2,7),-F(1,13),F(1,7)); z=tuple(sum(pair)/2 for pair in p['affine_box'])
    mid=actual(A,z,(F(0),)*11)
    corner_average=sum(actual(A,rec['affine_corner'],(F(0),)*11) for rec in p['records'])/16
    check('joint16-corner interpolation exact for nonlinear fixture',mid==corner_average)
    weight=p['context']['anchor_distance']*p['context']['sign_margin']/50
    norm_support=max([abs(a[j])/weight for j in range(3)]+[sum(a[3+i]*sign[i] for i in (0,1)) for sign in product((-1,1),repeat=2)])
    check('dual equals independent weighted-ball extreme supports',cert['feedback']['dual_norm']==norm_support)
    lp=k.perspective_lp(p)
    point=(cert['scale'],)+cert['scaled_slopes']+(cert['scaled_intercept'],)+tuple(
        term for rec in cert['corner_bounds'] for term in rec['slope_error_lower'])
    check('all218 reconstructed inequalities independently checked',len(lp['rows'])==218 and all(sum(x*y for x,y in zip(row,point))<=rhs for row,rhs in zip(lp['rows'],lp['rhs'])))
    objective=sum(x*y for x,y in zip(lp['objective'],point))+lp['objective_constant']
    check('linear objective uses rho and E exactly once',objective==cert['perspective_lower'])
    check('saturated scale equals unscaled feedback',cert['perspective_lower']==cert['feedback']['feedback_lower'])
    for factor in (F(1,3),F(2,3),F(5,6)):
        other=k.certify_perspective(p,cert['scale']*factor,tuple(v*factor for v in cert['scaled_slopes']))
        check('loose scale recovers identical common slopes '+str(factor),other['common_slopes']==a and other['common_intercept']==cert['common_intercept'])
        check('loose bound dominated by actual feedback '+str(factor),other['perspective_lower']<=other['profile_lower'])
    # t=0 is an LP closure, never an executable division/positive certificate.
    v=(F(1,1000),-F(1,1000),0,F(1,2000),-F(1,2000))
    dx=tuple((lo-x,hi-x) for (lo,hi),x in zip(p['context']['inner_box'][:3],p['wedge_anchor']))
    errors=tuple(min(-v[j]*delta for delta in dx[j]) for j in range(3))
    z0=min(sum(errors)-sum(v[j]*p['wedge_anchor'][j] for j in range(3))
           -sum(v[3+j]*rec['affine_corner'][2+j] for j in range(2)) for rec in p['records'])
    zero=(F(0),)+v+(z0,)+errors*16
    check('closure t0 witness satisfies allLP rows',all(sum(x*y for x,y in zip(row,zero))<=rhs for row,rhs in zip(lp['rows'],lp['rhs'])))
    check('t0 objective is nonpositive',sum(x*y for x,y in zip(lp['objective'],zero))+lp['objective_constant']<=0)
    check('t0 division refused',refuses(lambda:k.certify_perspective(p,0,v)))
    # An optimizer's enormous intercept is ignored and cannot forge the bound.
    proposal_vector=[0.25]+[float(q)/4 for q in a]+[1e100]+[0.0]*48
    with patch('scipy.optimize.linprog',return_value=SimpleNamespace(status=0,x=proposal_vector)):
        proposed=k.propose_common_slopes(p)
    check('forged optimizer intercept ignored',proposed['certificate']['common_intercept']==cert['common_intercept'])
    check('proposed rational slopes reverified independently',k.verify_perspective(p,proposed['certificate']))
    check('numerical solver cannot assert optimality',proposed['exact_optimality_proved'] is False)
    with patch('scipy.optimize.linprog',side_effect=RuntimeError('generic audit failure')):
        failed=k.propose_common_slopes(p)
    check('optimizer exception falls back to verified zero slopes',failed['certificate']['common_slopes']==(F(0),)*5 and k.verify_perspective(p,failed['certificate']))
    for field,value in (('scaled_intercept',F(1000)),('scale',True),('profile_lower',F(1000)),('all16_corner_algebra_checked',1)):
        forged=deepcopy(cert);forged[field]=value
        check('certificate corruption rejected '+field,not k.verify_perspective(p,forged))
    changed=deepcopy(p);changed['records'][0]['half_second_remainder_interval']=(-100,100)
    check('changed corner radius invalidates old witness',not k.verify_perspective(changed,cert))
    changed=deepcopy(p);changed['context']['source_tag']='foreign'
    check('different source context invalidates old witness',not k.verify_perspective(changed,cert))
    records=deepcopy(p['records']); records[0]['corner_bits']=(False,0,0,0)
    check('Boolean corner-bit alias rejected',refuses(lambda:k.corner_profile_problem(p['context'],p['affine_box'],p['wedge_anchor'],records)))
    records=deepcopy(p['records']); records[0]['base_gradient_intervals']=((F(0),F(1)),)*2
    check('missing gradient coordinate rejected',refuses(lambda:k.corner_profile_problem(p['context'],p['affine_box'],p['wedge_anchor'],records)))
    for field in ('enclosure_provenance_verified','anchor_sign_transport_premises_verified','unconditional_optical_exclusion_proved','physical_existence_proved','outer_identifiability_proved'):
        check('scope flag remains false '+field,cert[field] is False)
    paths=[AUTHOR,NOTE,'paper/CORNER_PROFILE_PERSPECTIVE_V14_2026_09_27.md',
           'experiments/corner_profile_perspective_control_2026_09_27.py',
           'experiments/results/universal_attack_2026_09_27/corner_profile_perspective_control.json',
           'experiments/corner_profile_perspective_independent_audit_v14_2026_09_27.py',
           'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py',
           'risley_lattice/seven_degree_outer_profile_v12_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
                independent_nonlinear_comparisons=comparisons,
                source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
                optical_states=0,optical_records=0,optical_expression_evaluations=0,
                optical_derivative_boxes=0,optical_forward_calls=0,
                verdict='No defect found. All corner, anchor, sign and transport source premises remain caller obligations.')
    target=ROOT/'experiments/results/universal_attack_2026_09_27/corner_profile_perspective_independent_audit_v14.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report=str(target))))


if __name__=='__main__':main()
