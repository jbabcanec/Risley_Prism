"""Unrelated generic whole-cell dual controls; no optical input is evaluated."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import coupled_profile_transport_v20_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def rejected(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    def row(weights,products=('z',)*4,rhs='z',base=(0,0)):
        return dict(row_coefficients=weights,baseline_coefficients=base,product_outputs=products,rhs_output=rhs)
    builder=arithmetic.ExpressionBuilder();q=builder.input('q')
    dag=builder.freeze({'z':builder.constant(0),'p':4*q,'m':-q,'quarter_square':q.square()/4,'square':q.square()})
    context=dict(row_ids=('a','b'),row_axes=(0,0),inequalities=(row((1,-1),('p','m','m','z')),),
        multipliers=(1,),distance_interval=(1,3),amplitude_intervals=((1,1),(1,1),(0,0)),
        values=(1,0),sample_count=2,axis_rms=(F(1,4),0))
    proof=k.certify_profile_transport(dag,{'q':(1,2)},**context)
    check('complete generic nonlinear cell excludes',proof['excluded'])
    check('common-product upper preserves correlation',proof['support_upper']==0)
    check('independent product upper is strictly weaker',-4+6+6==8>proof['support_upper'])
    check('all16 expressions retain the original operation prefix',len(proof['corner_upper_bounds'])==16 and proof['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('fresh whole-cell certificate replay',k.verify_profile_transport(dag,{'q':(1,2)},proof,**context))
    comparisons=0
    for qq,dd in product((F(1),F(5,4),F(3,2),F(7,4),F(2)),(F(1),F(3,2),F(2),F(5,2),F(3))):
        exact=-2*qq*dd
        assert exact<=proof['support_upper'];comparisons+=1
    check('25 independent whole-family support comparisons',comparisons==25)
    check('generic source provenance is not inferred',not proof['actual_source_binding_verified'] and not proof['caller_inequality_provenance_verified'])

    curved={**context,'inequalities':(row((1,-1),rhs='square'),),'axis_rms':(0,0)}
    center=k.certify_profile_transport(dag,{'q':(0,0)},**curved)
    whole=k.certify_profile_transport(dag,{'q':(-1,1)},**curved)
    check('anchor gap can be positive',center['excluded'])
    check('whole nonlinear family retains endpoint equality fit',not whole['excluded'] and whole['support_upper']==1)
    restricted={**curved,'inequalities':(row((1,-1),rhs='quarter_square'),),'axis_rms':(F(1,4),0)}
    smaller=k.certify_profile_transport(dag,{'q':(-1,1)},**restricted)
    check('bounded nonlinear variation leaves positive whole-cell gap',smaller['excluded'] and smaller['support_upper']==F(1,4))
    bad=deepcopy(proof);bad['corner_upper_bounds']=bad['corner_upper_bounds'][:-1]
    check('missing corner invalidates replay',not k.verify_profile_transport(dag,{'q':(1,2)},bad,**context))
    check('changed nonlinear cell invalidates replay',not k.verify_profile_transport(dag,{'q':(1,3)},proof,**context))
    check('changed observation invalidates replay',not k.verify_profile_transport(dag,{'q':(1,2)},proof,**{**context,'values':(2,0)}))
    bad=deepcopy(proof);bad['program']['actual_source_binding_verified']=True
    check('invented source binding invalidates replay',not k.verify_profile_transport(dag,{'q':(1,2)},bad,**context))

    both=dict(row_ids=('x0','x1','y0','y1'),row_axes=(0,0,1,1),
        inequalities=(row((1,-1,0,0)),row((0,0,1,-1))),multipliers=(1,1),distance_interval=(1,2),
        amplitude_intervals=((0,0),)*3,values=(1,0,1,0),sample_count=2,axis_rms=(F(1,2),F(1,2)))
    equality=k.certify_profile_transport(dag,{'q':(0,1)},**both)
    check('two independent axis budgets remain separate',equality['noise_squared']==(1,1))
    check('two-axis strict boundary equality survives',not equality['excluded'] and equality['gap']==2)
    strict=k.certify_profile_transport(dag,{'q':(0,1)},**{**both,'values':(F(3,2),0,1,0)})
    check('strict two-axis gap excludes',strict['excluded'])
    larger=k.certify_profile_transport(dag,{'q':(0,1)},**{**both,'values':(F(3,2),0,1,0),'sample_count':8})
    check('original larger N is not silently replaced by selected count',not larger['excluded'])
    cancel=dict(row_ids=('u','v','w'),row_axes=(0,0,0),inequalities=(row((1,-1,0)),row((0,1,-1))),
        multipliers=(1,1),distance_interval=(1,2),amplitude_intervals=((0,0),)*3,
        values=(1,0,0),sample_count=3,axis_rms=(F(1,3),0))
    chain=k.certify_profile_transport(dag,{'q':(0,1)},**cancel)
    check('intermediate noise cancels before charging',chain['program']['context']['row_weights']==(1,0,-1) and chain['noise_squared']==(F(2,3),0))
    check('combined signed functional yields a strict certificate',chain['excluded'])
    base={**context,'inequalities':(row((1,0),base=(-1,0)),row((0,-1),base=(1,0))),'multipliers':(1,1)}
    check('exact unbounded baseline cancellation accepted',k.certify_profile_transport(dag,{'q':(0,1)},**base)['excluded'])
    check('tiny nonzero unbounded baseline residual refuses certificate',k.certify_profile_transport(dag,{'q':(0,1)},**{**base,'multipliers':(1,F(1000001,1000000))})['status']=='unresolved')
    check('negative multipliers refused',k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'multipliers':(-1,)})['status']=='unresolved')
    check('Boolean multipliers refused',k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'multipliers':(True,)})['status']=='unresolved')
    check('zero distance refused',k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'distance_interval':(0,1)})['status']=='unresolved')
    check('repeated row identifier refused',k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'row_ids':('a','a')})['status']=='unresolved')
    check('floating coefficient refused',k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'inequalities':(row((1.0,-1)),)})['status']=='unresolved')
    rejected('Boolean original sample count refused',lambda:k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'sample_count':True}))
    rejected('too few original rows refused',lambda:k.certify_profile_transport(dag,{'q':(0,1)},**{**context,'sample_count':1}))
    capped=k.certify_profile_transport(dag,{'q':(0,1)},**context,max_nodes=0)
    check('node cap leaves unresolved',capped['status']=='unresolved' and not capped['excluded'])
    limited=k.certify_profile_transport(dag,{'q':(0,1)},**context,max_operations=0)
    check('enclosure cap leaves unresolved',limited['status']=='unresolved' and not limited['excluded'])
    builder2=arithmetic.ExpressionBuilder();qq=builder2.input('q');badroot=(qq-2).sqrt()
    invalid=builder2.freeze({'z':0*badroot,'p':4*qq,'m':-qq})
    check('unused original invalid domain remains unresolved',k.certify_profile_transport(invalid,{'q':(0,1)},**context)['status']=='unresolved')
    zero=k.certify_profile_transport(dag,{'q':(0,1)},**{**both,'multipliers':(0,0)})
    check('zero functional never fabricates separation',not zero['excluded'] and zero['gap']==0)

    paths=['risley_lattice/coupled_profile_transport_v20_2026_09_27.py','experiments/coupled_profile_transport_v20_2026_09_27.py',
        'paper/COUPLED_PROFILE_TRANSPORT_V20_2026_09_27.md','risley_lattice/rotor_product_support_v19_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py','risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py','paper/SEVEN_DEGREE_ROTOR_TRANSPORT_2026_09_27.md',
        'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt',
        'tmp/common_baseline_affine_research_v18_2026_09_27/source_index.json',
        'tmp/coupled_profile_research_v20_2026_09_27/jansson_2004_crossref.json',
        'tmp/coupled_profile_research_v20_2026_09_27/source_index.json']
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_family_comparisons=comparisons,
        complete_product_corners=16,constant_unbounded_baseline_cancellation=True,
        fixed_dual_across_nonlinear_cell=True,original_separate_axis_RMS_preserved=True,
        conditional_finite_cover_theorem_only=True,actual_inequality_source_adapter_implemented=False,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/coupled_profile_transport_v20.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),generic_comparisons=comparisons)))


if __name__=='__main__':main()
