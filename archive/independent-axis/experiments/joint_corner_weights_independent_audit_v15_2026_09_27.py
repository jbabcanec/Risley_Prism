"""Independent generic signed-row/LP audit. No optical evaluator or data."""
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
from risley_lattice import joint_corner_weights_v15_2026_09_27 as k


def fixture():
    r=F(1,1000);A0=(F(1,5),-F(1,7),F(1,9));P0=(-F(1,5),F(1,3))
    inner=((-F(1,4),F(1,2)),(-F(1,3),F(1,4)),(F(1,9),F(1,9)),(-F(2),F(1)),(-F(1),F(2)))
    outer=((-r,r),)*11+((50-r,50+r),(4-r,4+r));affine=outer[-2:]+inner[3:]
    context=dict(outer_box=outer,inner_box=inner,anchor_outer=(0,)*11+(50,4),
        anchor_inner=A0+P0,anchor_distance=50,sign_margin=F(1,2),anchor_residual=F(1,5),
        outer_variation=F(1,20),allowance=F(1,1000),source_tag='independent uncertain two-polynomial generic34-row record')
    a=(F(1,20),-F(1,30),F(1,25));c=(F(1,40),-F(1,50),F(1,60))
    dx=tuple((lo-x,hi-x) for (lo,hi),x in zip(inner[:3],A0));rows=[]
    for sign in (1,-1):
        records=[]
        for bits in product((0,1),repeat=4):
            d,g,px,py=tuple(pair[bit] for pair,bit in zip(affine,bits))
            base=F(sign,10)+(d-50)+(g-4)+(px+2*py)/20+sign*sum(v*x for v,x in zip(a,A0))
            cross=[u*v/500 for u in dx[0] for v in dx[1]]
            Q=(-d*max(v*v for v in dx[1])/10000+min(cross),
               g*max(v*v for v in dx[0])/1000+max(cross))
            G=tuple((c[j]+sign*a[j]-r,c[j]+sign*a[j]+r) for j in range(3))
            records.append(dict(corner_bits=bits,base_value_interval=(base-11*r,base+11*r),
                                base_gradient_intervals=G,half_second_remainder_interval=Q))
        rows.append(('first' if sign==1 else 'second',records))
    return k.joint_corner_problem(context,affine,A0,rows),a,c


def values(A,z,h):
    A0=(F(1,5),-F(1,7),F(1,9));a=(F(1,20),-F(1,30),F(1,25));c=(F(1,40),-F(1,50),F(1,60))
    d,g,px,py=z;delta=tuple(x-y for x,y in zip(A,A0))
    common=sum(h)+(d-50)+(g-4)+(px+2*py)/20+sum((c[j]+h[j])*delta[j] for j in range(3))
    common+=g*delta[0]**2/1000-d*delta[1]**2/10000+delta[0]*delta[1]/500
    signed=F(1,10)+sum(x*y for x,y in zip(a,A))
    return (common+signed,common-signed)


def lp_point(cert):
    proof=cert['perspective_certificate'];t=proof['scale'];weights=cert['proposal']['row_weights']
    return ((t,)+proof['scaled_slopes']+(proof['scaled_intercept'],)+
            tuple(v for rec in proof['corner_bounds'] for v in rec['slope_error_lower'])+
            tuple(t*max(v,0) for v in weights)+tuple(t*max(-v,0) for v in weights))


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def refuses(action):
        try:action();return False
        except (ValueError,TypeError):return True
    p,a,c=fixture();lp=k.joint_perspective_lp(p)
    weight_cases=((F(1,2),-F(1,2)),(-F(1,4),F(3,4)),(F(2,5),-F(1,5)))
    certs=[];endpoint_comparisons=0
    for case,w in enumerate(weight_cases):
        total,diff=sum(w),w[0]-w[1]
        slopes=tuple(diff*a[j]+total*c[j] for j in range(3))+(total/20,total/10)
        cert=k.certify_row_combination(p,w,slopes);certs.append(cert)
        check('uncertain nonzero-anchor proof replay '+str(case),k.verify_row_combination(p,cert))
        combined=k.combined_corner_problem(p,w)
        for index,rec in enumerate(combined['records']):
            original=(p['row_records'][0][index],p['row_records'][1][index])
            keys=('base_value_interval','half_second_remainder_interval')
            for key in keys:
                possible=[sum(v*x for v,x in zip(w,endpoints)) for endpoints in product(*(r[key] for r in original))]
                assert rec[key]==(min(possible),max(possible));endpoint_comparisons+=1
            for j in range(3):
                possible=[sum(v*x for v,x in zip(w,endpoints)) for endpoints in product(*(r['base_gradient_intervals'][j] for r in original))]
                assert rec['base_gradient_intervals'][j]==(min(possible),max(possible));endpoint_comparisons+=1
        x=lp_point(cert)
        check('exact59-variable/219-row feasibility '+str(case),len(x)==59 and len(lp['rows'])==219 and all(sum(v*y for v,y in zip(row,x))<=b for row,b in zip(lp['rows'],lp['rhs'])))
        check('exact variable bounds '+str(case),all((lo is None or v>=lo) and (hi is None or v<=hi) for v,(lo,hi) in zip(x,lp['bounds'])))
        check('raw objective and feedback match '+str(case),sum(v*y for v,y in zip(lp['objective'],x))+lp['objective_constant']==cert['perspective_certificate']['perspective_lower'])
    check('240 independent signed endpoint extrema',endpoint_comparisons==240)
    check('single third wedge remains retained',p['context']['inner_box'][2]==(F(1,9),F(1,9)))
    # Complete a generic34-row record whose32 sign rows realize the inverse norm.
    x0=p['context']['anchor_inner'];w0=F(1,2)
    normals=[tuple(F(3,8)*w0*s for s in signs)+tuple(F(3,8)*(sgn if j==axis else 0) for j in (0,1))
             for signs in product((-1,1),repeat=3) for axis in (0,1) for sgn in (-1,1)]
    anchor_values=values(x0[:3],(F(50),F(4),x0[3],x0[4]),(F(0),)*11)
    check('declared anchor residual covers actual generic anchor',max(map(abs,anchor_values))<=p['context']['anchor_residual'])
    delta1=max(abs(lo-x) for pair,x in zip(p['context']['inner_box'][:3],x0[:3]) for lo in pair)
    # Uniform direct telescope: geometry changes r each; h sum11r; three h*delta,
    # plus geometry coefficients in the common quadratic.
    r=F(1,1000)
    variation=13*r+3*r*delta1+r*delta1**2/F(1000)+r*delta1**2/F(10000)
    check('declared outer transport dominates direct generic telescope',variation<p['context']['outer_variation'])
    comparisons=0
    grid=lambda pair:(pair[0],sum(pair)/2,pair[1])
    for A1,A2,d,g,px,py,hsign in product(*(grid(p['context']['inner_box'][j]) for j in (0,1)),
                                      *(grid(pair) for pair in p['affine_box']),(-1,0,1)):
        A=(A1,A2,F(1,9));z=(d,g,px,py);h=(r*hsign,)*11;rows=values(A,z,h)
        physical_inner=A+(px,py);delta=tuple(v-a for v,a in zip(physical_inner,x0))
        stable=[sum(v*q for v,q in zip(normal,delta)) for normal in normals]
        supremum=max(map(abs,rows+tuple(stable)))
        norm=w0*sum(abs(v) for v in delta[:3])+max(abs(v) for v in delta[3:])
        assert max(stable)==F(3,8)*norm
        for cert,w in zip(certs,weight_cases):
            proof=cert['perspective_certificate'];slopes=proof['common_slopes']
            plane=proof['common_intercept']+sum(v*x for v,x in zip(slopes,physical_inner))
            combination=sum(v*x for v,x in zip(w,rows))
            assert plane<=combination<=supremum
            assert cert['profile_lower']<=supremum
        comparisons+=1
    check('2187 full generic34-row sup-record comparisons',comparisons==2187)
    # Nonzero v IS permitted at t0; u0 and source-corner interpolation prohibit
    # a positive objective. This corrects the original draft wording.
    v=(F(1,100),-F(1,200),F(1,500),F(1,1000),-F(1,1000))
    dx=tuple((lo-a,hi-a) for (lo,hi),a in zip(p['context']['inner_box'][:3],p['wedge_anchor']))
    errors=tuple(min(-v[j]*delta for delta in dx[j]) for j in range(3))
    z0=min(sum(errors)-sum(v[j]*p['wedge_anchor'][j] for j in range(3))
           -v[3]*rec['affine_corner'][2]-v[4]*rec['affine_corner'][3] for rec in p['row_records'][0])
    x=(F(0),)+v+(z0,)+errors*16+(F(0),)*4
    check('nonzero slopes are feasible on t0 face',any(v) and all(sum(a*b for a,b in zip(row,x))<=rhs for row,rhs in zip(lp['rows'],lp['rhs'])))
    check('t0 objective cannot exceed minus B',sum(a*b for a,b in zip(lp['objective'],x))+lp['objective_constant']<=-p['context']['anchor_residual']-p['context']['outer_variation'])
    # A signed-variable overlap can only add interval uncertainty. Verify an
    # overlapped LP point against a fresh net-weight certificate.
    cert=certs[2];tau=F(1,4);slopes=cert['proposal']['common_slopes'];v=tuple(tau*a for a in slopes)
    plus=tuple(tau*max(a,0)+F(1,100) for a in weight_cases[2])
    minus=tuple(tau*max(-a,0)+F(1,100) for a in weight_cases[2]);errors=[];caps=[]
    for index,rec in enumerate(p['row_records'][0]):
        sources=(p['row_records'][0][index],p['row_records'][1][index]);terms=[]
        for j in range(3):
            lo=sum(plus[i]*sources[i]['base_gradient_intervals'][j][0]-minus[i]*sources[i]['base_gradient_intervals'][j][1] for i in range(2))
            hi=sum(plus[i]*sources[i]['base_gradient_intervals'][j][1]-minus[i]*sources[i]['base_gradient_intervals'][j][0] for i in range(2))
            terms.append(min((g-v[j])*delta for g in (lo,hi) for delta in dx[j]))
        base=sum(plus[i]*(sources[i]['base_value_interval'][0]+sources[i]['half_second_remainder_interval'][0])
                 -minus[i]*(sources[i]['base_value_interval'][1]+sources[i]['half_second_remainder_interval'][1]) for i in range(2))
        caps.append(base+sum(terms)-sum(v[j]*p['wedge_anchor'][j] for j in range(3))-v[3]*rec['affine_corner'][2]-v[4]*rec['affine_corner'][3]);errors.extend(terms)
    x=(tau,)+v+(min(caps),)+tuple(errors)+plus+minus
    check('overlapped signed variables exact feasibility',all(sum(a*b for a,b in zip(row,x))<=rhs for row,rhs in zip(lp['rows'],lp['rhs'])))
    check('net-weight reconstruction dominates overlapped LP lower',sum(a*b for a,b in zip(lp['objective'],x))+lp['objective_constant']<=cert['profile_lower'])
    # Never trust an optimizer objective, its intercept, or its failure flag.
    fake=[0.0]*59;fake[0]=0.25;fake[6]=1e100;fake[55]=0.5;fake[58]=0.5
    with patch('scipy.optimize.linprog',return_value=SimpleNamespace(status=4,x=fake,fun=-1e100)):
        prop=k.propose_joint_weights(p)
    check('excessive numerical weight norm repaired exactly',prop['proposal']['row_weights']==(F(1,2),-F(1,2)))
    check('failed-status valid proposal independently replays',k.verify_row_combination(p,prop['certificate']))
    check('false numerical intercept ignored',prop['certificate']['profile_lower']<1)
    for badx in (None,[0.0]*58,[float('nan')]*59):
        with patch('scipy.optimize.linprog',return_value=SimpleNamespace(status=0,x=badx)):
            prop=k.propose_joint_weights(p)
        check('unusable optimizer vector retains verified zero proposal '+str(type(badx)),prop['proposal']['row_weights']==(F(0),F(0)) and k.verify_row_combination(p,prop['certificate']))
    for field,value in (('profile_lower',100),('row_weight_l1',True),('exact_optimality_proved',True)):
        bad=deepcopy(certs[0]);bad[field]=value
        check('certificate corruption rejected '+field,not k.verify_row_combination(p,bad))
    bad=deepcopy(p);bad['row_records'][1][3]['base_gradient_intervals']=((0,0),)*3
    check('changed actual row enclosures invalidate old certificate',not k.verify_row_combination(bad,certs[0]))
    bad=deepcopy(certs[0]);bad['proposal']['row_ids']=tuple(reversed(bad['proposal']['row_ids']))
    check('row order remains caller-bound',not k.verify_row_combination(p,bad))
    check('Boolean weight alias refused',refuses(lambda:k.certify_row_combination(p,(True,0),(0,)*5)))
    check('over-unit row weights refused',refuses(lambda:k.certify_row_combination(p,(1,-1),(0,)*5)))
    for flag in ('exact_optimality_proved','enclosure_provenance_verified','optical_source_binding_verified','anchor_sign_transport_premises_verified','unconditional_optical_exclusion_proved','physical_existence_proved'):
        check('scope remains false '+flag,certs[0][flag] is False)
    paths=('risley_lattice/joint_corner_weights_v15_2026_09_27.py',
           'paper/JOINT_CORNER_WEIGHTS_V15_2026_09_27.md',
           'experiments/joint_corner_weights_v15_control_2026_09_27.py',
           'experiments/results/universal_attack_2026_09_27/joint_corner_weights_v15_control.json',
           'paper/JOINT_CORNER_WEIGHTS_INDEPENDENT_AUDIT_V15_2026_09_27.md',
           'experiments/joint_corner_weights_independent_audit_v15_2026_09_27.py',
           'risley_lattice/corner_profile_perspective_v14_2026_09_27.py',
           'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
                exact_generic_sup_record_comparisons=comparisons,
                independent_signed_endpoint_comparisons=endpoint_comparisons,
                nonzero_slope_tau_zero_face_checked=True,lp_variables=59,lp_inequalities=219,
                exact_optimality_proved=False,optical_states=0,optical_records=0,
                optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
                source_sha256={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in paths})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/joint_corner_weights_independent_audit_v15.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report=str(out))))


if __name__=='__main__':main()
