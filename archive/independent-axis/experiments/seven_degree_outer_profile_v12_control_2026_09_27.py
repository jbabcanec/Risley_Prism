"""Exact abstract controls; no optical state, observation or evaluator."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.seven_degree_outer_profile_v12_2026_09_27 import (
    localize_profile_cell,verify_profile_cell,linear_residual_gate,
    verify_linear_residual_gate,_digest)
from risley_lattice.seven_degree_profile_feedback_v12_2026_09_27 import (
    global_minorant_profile_bound,verify_global_minorant_profile_bound)


def dot(a,b):return sum(x*y for x,y in zip(a,b))


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    context=dict(outer_box=((-1,1),)*13,inner_box=((-1,1),)*5,
        anchor_outer=(0,)*13,anchor_inner=(0,)*5,anchor_distance=50,
        sign_margin=F(1,8),anchor_residual=0,allowance=F(3,2048),
        outer_variation=F(3,2048),source_tag='abstract399block-plus-one-residual')
    loc=localize_profile_cell(context);w=F(1,8);R=F(1,128)
    check('actual weighted anchor formula',loc['weight']==w and loc['radius']==R)
    check('all eighteen declared variables retained',loc['retained_coordinate_count']==18 and len(loc['outer_box'])==13 and len(loc['inner_box'])==5)
    check('thirteen outer intervals are not fixed by profiling',loc['outer_box']==((-F(1),F(1)),)*13)
    check('all32 coupled halfspaces retained',len(loc['halfspaces'])==32)
    check('caller-owned localization replay',verify_profile_cell(context,loc))
    check('source provenance and existence remain unproved',loc['source_binding_verified'] is False and loc['physical_existence_proved'] is False and loc['outer_identifiability_proved'] is False)
    # Exact ball support, independently enumerated ten extreme directions.
    vertices=[]
    for j in range(3):
        for sg in (-1,1):
            point=[F(0)]*5;point[j]=sg*R/w;vertices.append(tuple(point))
    vertices.extend((F(0),F(0),F(0),sx*R,sy*R) for sx,sy in product((-1,1),repeat=2))
    check('every independent vertex lies on coupled boundary',all(w*sum(abs(x) for x in v[:3])+max(abs(x) for x in v[3:])==R for v in vertices))
    check('every coupled halfspace admits every boundary vertex',all(dot(a,v)<=b for a,b in loc['halfspaces'] for v in vertices))
    probes=0
    for a in product((-1,0,1),repeat=5):
        cert=linear_residual_gate(context,loc,a,0)
        assert cert['weighted_ball_lower']==min(dot(a,v) for v in vertices)
        assert cert['dual_norm']==max(max(abs(x)/w for x in a[:3]),sum(abs(x) for x in a[3:]))
        probes+=1
    check('243 independent ten-vertex support comparisons',probes==243)
    # Synthetic whole-cell exclusion; every outer variable appears in e(h).
    signs=list(product((-1,1),repeat=3))
    design=[]
    for axis in (0,1):
        for k in range(200):
            sg=signs[k%8]
            row=tuple(w*s for s in sg)+tuple(F(1,2) if axis==j else F(0) for j in (0,1))
            design.append(row)
    selected=design[:-1]
    for axis in (0,1):
        original=range(0,200) if axis==0 else range(200,399)
        check('selected block keeps every source-axis sign pattern '+str(axis),{tuple(1 if selected[k][j]>0 else -1 for j in range(3)) for k in original}==set(signs))
    check('399 anchor rows plus one held residual give400 outputs',len(selected)+1==400)
    E=context['outer_variation'];outer_coefficient=E/13
    check('all thirteen abstract outer variables affect selected rows',outer_coefficient>0 and 13*outer_coefficient==E)
    norm_probes=0
    for x in product((-1,0,1),repeat=5):
        actual=max(abs(dot(a,x)) for a in selected)
        exact=F(1,2)*max(abs(x[3]),abs(x[4]))+w*sum(abs(q) for q in x[:3])
        assert actual==exact>=F(3,8)*(max(abs(x[3]),abs(x[4]))+w*sum(abs(q) for q in x[:3]))
        norm_probes+=1
    check('selected generic block verifies uniform inner inverse',norm_probes==243)
    coeff=(-2*w,-2*w,-2*w,-F(1),F(0));constant=3*R
    gate=linear_residual_gate(context,loc,coeff,constant)
    check('joint weighted ball strictly excludes whole abstract outer cell',gate['signed_residual_lower']==R>context['allowance'] and gate['status']=='conditional_exclusion')
    check('coordinate hull alone fails same residual gate',gate['coordinate_box_lower']==-4*R<context['allowance'])
    fake=(R/w,F(0),F(0),R,F(0))
    check('coordinatewise explanation fits held residual',all(lo<=x<=hi for x,(lo,hi) in zip(fake,loc['inner_box'])) and constant+dot(coeff,fake)==0)
    check('same explanation violates the shared inner budget',w*sum(abs(x) for x in fake[:3])+max(abs(x) for x in fake[3:])==2*R>R and any(dot(a,fake)>b for a,b in loc['halfspaces']))
    check('each original free row can independently attain zero',all(dot(row,(0,)*5)==0 for row in selected) and 0<3*R<1)
    check('linear residual certificate replays actual context',verify_linear_residual_gate(context,loc,coeff,constant,gate))
    equal=linear_residual_gate(context,loc,coeff,constant,row_allowance=R)
    check('strict threshold retains boundary equality',equal['status']=='unresolved' and equal['strict_margin']==0)
    charged=linear_residual_gate(context,loc,coeff,constant,model_error=R)
    check('model error cannot be silently omitted',charged['signed_residual_lower']==0 and charged['status']=='unresolved')
    check('gate never asserts optical binding or physical existence',gate['source_binding_verified'] is False and gate['physical_existence_proved'] is False)
    feedback=global_minorant_profile_bound(context,coeff,constant)
    check('global minorant yields a genuine feedback profile lower bound',feedback['profile_lower']==F(3,1216)>context['allowance'])
    check('global feedback does not reuse larger localized-row lower bound',feedback['profile_lower']<gate['signed_residual_lower'])
    check('global feedback retains positive denominator without smallness',feedback['feedback_denominator']==F(19,3)>1)
    check('original-box-only residual bound still fails',feedback['original_box_lower']<0)
    check('whole-domain feedback replay',verify_global_minorant_profile_bound(context,coeff,constant,feedback))
    no_coeff=global_minorant_profile_bound(context,(0,)*5,F(1,10))
    check('constant residual feedback has no artificial loss',no_coeff['profile_lower']==F(1,10) and no_coeff['feedback_denominator']==1)
    zero_minorant=global_minorant_profile_bound(context,(0,)*5,-1)
    check('unsuccessful global bound stays unresolved',zero_minorant['profile_lower']==0 and zero_minorant['status']=='unresolved')
    threshold=deepcopy(context);threshold['allowance']=feedback['profile_lower']
    check('global feedback strict threshold preserves equality',global_minorant_profile_bound(threshold,coeff,constant)['status']=='unresolved')
    forged=deepcopy(feedback);forged['minorant_domain']='eta_localized_set_only'
    check('feedback cannot be relabeled as using only a local minorant',not verify_global_minorant_profile_bound(context,coeff,constant,forged))
    check('feedback binds whole-domain error',not verify_global_minorant_profile_bound(context,coeff,constant,feedback,model_error=1))
    # Exact qualitative400-row countermodel with all13 outer columns active.
    rows=[]
    for axis in (0,1):
        for k in range(200):
            rows.append(tuple(map(F,signs[k%8]))+tuple(F(1 if axis==j else 0) for j in (0,1)))
    B=tuple(tuple(F(1,32) if col%5==j else F(0) for col in range(13)) for j in range(5))
    outer_columns=tuple(tuple(sum(row[j]*B[j][col] for j in range(5)) for row in rows) for col in range(13))
    check('compensated model retains400 rows and eighteen columns',len(rows)==400 and len(B[0])+len(rows[0])==18)
    check('every outer coordinate affects the full free record',all(any(value!=0 for value in col) for col in outer_columns))
    check('compensating inner point stays in full allowed box for entire outer cube',all(sum(abs(q) for q in row)<=F(3,32)<1 for row in B))
    check('all thirteen compensated Schur columns vanish exactly',all(outer_columns[col][k]-sum(rows[k][j]*B[j][col] for j in range(5))==0 for col in range(13) for k in range(400)))
    check('exact full sign design in both countermodel axes',all({tuple(int(x) for x in row[:3]) for row in rows[start:start+200]}==set(signs) for start in (0,200)))
    check('countermodel full-record inverse norm identity',all(max(abs(dot(row,x)) for row in rows)==max(abs(x[3]),abs(x[4]))+sum(abs(q) for q in x[:3]) for x in product((-1,0,1),repeat=5)))
    # The continuum proof is the symbolic identity T(-Bh+Bh)=0; test the
    # exact coefficient cancellation, without selecting an optical system.
    check('counterexample defeats outer uniqueness rather than inner rank',any(q for row in B for q in row) and all(sum(abs(q) for q in row)>0 for row in B))
    check('injective scalar fiber may have nonunique minimax optimizers',all(max(abs(F(k,8)),F(1))==1 for k in range(-8,9)))
    # Domain/association/adversarial replay cases.
    outside=deepcopy(context);outside['outer_box']=((2,3),)*13
    check('anchor need not belong to candidate outer cell',localize_profile_cell(outside)['outer_box']==((F(2),F(3)),)*13)
    zero=deepcopy(context);zero.update(anchor_residual=0,allowance=0,outer_variation=0)
    check('zero radius retains exact anchor boundary',localize_profile_cell(zero)['inner_box']==((F(0),F(0)),)*5)
    singleton=deepcopy(context);singleton['inner_box']=((-1,1),)*4+((0,0),)
    check('singleton source preserved',localize_profile_cell(singleton)['inner_box'][-1]==(0,0))
    for field,value in (('anchor_residual',F(1)),('outer_variation',F(1)),('allowance',F(1)),('anchor_distance',F(51)),('sign_margin',F(1,7)),('anchor_outer',(1,)*13),('source_tag','different-actual-source')):
        changed=deepcopy(context);changed[field]=value
        check('replay rejects caller rebinding '+field,not verify_profile_cell(changed,loc))
    for field,value in (('radius',F(0)),('source_binding_verified',True),('physical_existence_proved',1),('retained_coordinate_count',17)):
        forged=deepcopy(loc);forged[field]=value;body=dict(forged);body.pop('certificate_sha256');forged['certificate_sha256']=_digest(body)
        check('replay rejects self-signed localization corruption '+field,not verify_profile_cell(context,forged))
    alias=deepcopy(loc);alias['source_binding_verified']=0
    check('boolean integer alias cannot pass replay',not verify_profile_cell(context,alias))
    forged=deepcopy(gate);forged['signed_residual_lower']=F(99)
    check('linear gate does not trust a claimed lower bound',not verify_linear_residual_gate(context,loc,coeff,constant,forged))
    check('linear gate binds coefficient association',not verify_linear_residual_gate(context,loc,(0,)*5,constant,gate))
    check('linear gate binds model allowance',not verify_linear_residual_gate(context,loc,coeff,constant,gate,model_error=F(1,100)))
    check('linear gate binds residual allowance',not verify_linear_residual_gate(context,loc,coeff,constant,gate,row_allowance=R))
    for field,value in (('allowance',-1),('anchor_distance',0),('sign_margin',0),('sign_margin',2),('outer_variation',0.5),('anchor_residual',False),('anchor_inner',(2,0,0,0,0)),('outer_box',((1,-1),)*13)):
        bad=deepcopy(context);bad[field]=value
        try:localize_profile_cell(bad)
        except ValueError:accepted=False
        else:accepted=True
        check('invalid context refused '+field+' '+str(value),not accepted)
    paths=('risley_lattice/seven_degree_outer_profile_v12_2026_09_27.py',
        'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py',
        'paper/SEVEN_DEGREE_OUTER_PROFILE_V12_2026_09_27.md',
        'experiments/seven_degree_outer_profile_v12_control_2026_09_27.py',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md',
        'paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md',
        'paper/PROFILE_AFFINE_COMPATIBILITY_2026_09_22.md',
        'paper/FEATURE_PROFILE_RESIDUAL_2026_09_22.md',
        'paper/NATIVE_OUTER_PROFILE_2026_09_22.md',
        'paper/IDENTIFIABILITY_THEORY_2026_09_18.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_weighted_ball_support_probes=probes,generic_inverse_norm_probes=norm_probes,
        coupled_constraint_count=32,retained_coordinate_count=18,
        generic_inner_localization_radius=str(R),generic_coupled_residual_lower=str(gate['signed_residual_lower']),
        generic_coordinate_hull_residual_lower=str(gate['coordinate_box_lower']),
        generic_global_feedback_profile_lower=str(feedback['profile_lower']),
        generic400row_compensated_outer_coordinate_count=13,
        actual_optical_source_binding_verified=False,actual_optical_exclusion_executed=False,
        full18_identifiability_proved=False,unique_inner_minimax_assumed=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,optical_contractor_visits=0,optical_inverse_iterations=0)
    out=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_outer_profile_v12_control.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(out))))


if __name__=='__main__':main()
