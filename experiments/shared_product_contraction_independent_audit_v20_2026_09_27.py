"""Independent exact generic audit; no optical or rotor values are constructed."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import shared_product_contraction_v20_2026_09_27 as k


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks;checks.append(name)
    def refuses(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    # An exact unrelated line, different from the author's active-set fixture.
    amplitudes=((F(2,3),F(2,3)),(0,0),(F(1,4),F(1,4)))
    cuts=(('r1floor',(0,-1,0,0),-2),('r3cap',(0,0,0,1),F(5,4)))
    p=k.product_problem((2,8),amplitudes,cuts,source_tag='independent-generic-line')
    expected=((F(3),F(5)),(F(2),F(10,3)),(F(0),F(0)),(F(3,4),F(5,4)))
    assignments={(0,'lower'):{1:F(3,2),6:F(3,2)},(0,'upper'):{4:4,7:4},
        (1,'lower'):{6:1},(1,'upper'):{1:1,4:F(8,3),7:F(8,3)},
        (3,'lower'):{1:F(3,8),6:F(3,8),4:1},(3,'upper'):{7:1}}
    def proposer(private,objective,sense,time):
        index=next((j for j,v in enumerate(objective) if v),None)
        return dict(status='wrong',claimed_bound=-10**20,multipliers=tuple(F(assignments.get((index,sense),{}).get(i,0)) for i in range(len(private['rows']))))
    result=k.contract_shared_products(p,proposer=proposer)
    rounded_expected=(expected[0],(expected[1][0],expected[1][1]+F(1,2**42)),expected[2],expected[3])
    check('all four line ranges contracted with safe multiplier rounding',result['coordinate_bounds']==rounded_expected and result['status']=='contracted')
    exact_mu=tuple(F(assignments[1,'upper'].get(i,0)) for i in range(len(p['rows'])))
    exact_upper=k.certify_product_bound(p,(0,1,0,0),exact_mu)
    check('exact rational witness attains the unrounded endpoint',exact_upper['bound']==F(10,3) and k.verify_product_bound(p,(0,1,0,0),exact_upper))
    check('zero product and singleton amplitude faces retained',result['amplitude_outer_bounds']==tuple(tuple(map(F,a)) for a in amplitudes))
    check('generic contraction fresh replay',k.verify_product_contraction(p,result))
    check('each exact line endpoint attains bounds',tuple((min(v[j] for v in ((F(3),F(2),F(0),F(3,4)),(F(5),F(10,3),F(0),F(5,4)))),max(v[j] for v in ((F(3),F(2),F(0),F(3,4)),(F(5),F(10,3),F(0),F(5,4))))) for j in range(4))==expected)
    comparisons=0
    for objective in product((-3,1),repeat=4):
        mu=tuple(F((i+sum(abs(v) for v in objective))%4,5) for i in range(8))
        slope=F(objective[0])+F(2,3)*objective[1]+F(1,4)*objective[3]
        actual=(min(3*slope,5*slope),max(3*slope,5*slope))
        lo=k.certify_product_bound(p,objective,mu,sense='lower')
        hi=k.certify_product_bound(p,objective,mu,sense='upper')
        assert lo['bound']<=actual[0]<=actual[1]<=hi['bound']
        assert lo['bound']>=lo['independent_box_bound'] and hi['bound']<=hi['independent_box_bound']
        assert k.verify_product_bound(p,objective,lo,sense='lower') and k.verify_product_bound(p,objective,hi)
        comparisons+=2
    check('32 signed objective poor-dual line comparisons',comparisons==32)
    incompatible=k.product_problem((2,8),amplitudes,(('r1cap',(0,1,0,0),2),('r3floor',(0,0,0,-1),-1)))
    witness=(0,0,0,0,0,0,3,8)
    exclude=k.certify_incompatibility(incompatible,witness)
    check('same-distance residual exactly cancels on nontrivial ratio line',exclude['excluded'] and exclude['proof']['bound']==-2 and exclude['proof']['residual_support']['bound']==0)
    check('independent products lose the contradiction',exclude['proof']['independent_box_bound']==10)
    check('joint contradiction fresh replay',k.verify_incompatibility(incompatible,exclude))
    boundary=k.product_problem((2,8),amplitudes,(('r1cap',(0,1,0,0),2),('r3floor',(0,0,0,-1),-F(3,4))))
    touching=k.certify_incompatibility(boundary,witness)
    check('exact ratio-line touching point retained',touching['proof']['bound']==0 and not touching['excluded'])
    singleton=k.product_problem((3,3),amplitudes)
    ss=k.product_linear_support((3,3),amplitudes,(-2,4,9,-3))
    check('all16 duplicate vertices retained for singleton domain',len(ss['vertices'])==16 and len(set(ss['vertices']))==1 and ss['bound']==-F(1,4))
    zero=k.product_problem((1,7),((0,0),)*3)
    check('all zero amplitudes retain entire distance prior',k.contract_shared_products(zero,max_proposals=0)['coordinate_bounds']==((1,7),(0,0),(0,0),(0,0)))
    for name,options in (('proposal cap',dict(max_proposals=0)),('row cap',dict(max_rows=0)),('bit cap',dict(max_rational_bits=1))):
        capped=k.contract_shared_products(p,proposer=proposer,**options)
        check(name+' keeps original joint domain unresolved',not capped['excluded'] and capped['coordinate_bounds']==p['coordinate_box'] and k.verify_product_contraction(p,capped))
    def hostile(private,objective,sense,time):
        private['rhs']=(-F(10**20),)*len(private['rhs'])
        private['coordinate_box']=((0,0),)*4
        return dict(status='optimal',claimed_bound=-10**20,multipliers=(0,)*len(private['rows']))
    hostile_result=k.contract_shared_products(p,proposer=hostile)
    check('mutating proposal copy and scores cannot narrow',hostile_result['coordinate_bounds']==p['coordinate_box'] and hostile_result['status']=='unresolved')
    for label,mu in (('NaN',(float('nan'),)*8),('boolean',(True,)*8),('wrong dimension',(1,))):
        r=k.contract_shared_products(p,proposer=lambda *args,mu=mu:dict(multipliers=mu))
        check('untrusted '+label+' proposal keeps all coordinates',r['coordinate_bounds']==p['coordinate_box'] and not r['excluded'])
    refuses('negative exact multipliers rejected',lambda:k.certify_product_bound(p,(1,0,0,0),(-1,)*8))
    refuses('nonpositive distance rejected',lambda:k.product_problem((0,1),amplitudes))
    refuses('negative amplitude interval rejected',lambda:k.product_problem((1,2),((-1,1),(0,0),(0,0))))
    bad=deepcopy(result);bad['events'][1]['index']=False
    check('equal Boolean objective alias rejected',bad==result and not k.verify_product_contraction(p,bad))
    bad=deepcopy(result);bad['events'][0]['proof']['residual_support']['vertices']=bad['events'][0]['proof']['residual_support']['vertices'][:-1]
    check('omitted product vertex rejected',not k.verify_product_contraction(p,bad))
    bad=deepcopy(p);bad['source_binding_verified']=True
    check('forged problem optical provenance rejected',not k.verify_product_contraction(bad,result))
    foreign=k.product_problem((2,7),amplitudes,cuts,source_tag='independent-generic-line')
    check('changed common distance invalidates replay',not k.verify_product_contraction(foreign,result))
    foreign=k.product_problem((2,8),amplitudes,tuple(reversed(cuts)),source_tag='independent-generic-line')
    check('changed actual cut ordering invalidates witness',not k.verify_product_contraction(foreign,result))
    check('caller expected resource policy is bound',not k.verify_product_contraction(p,result,expected_settings={**result['settings'],'max_proposals':8}))

    # A distinct two-axis shared-noise cancellation with five original samples.
    ids=('x0','x1','x2','y0','y1');keys=((0,0),(1,0),(2,0),(0,1),(1,1));values=(3,1,0,2,0)
    options=dict(sample_count=5,axis_rms=(F(1,5),F(1,2)))
    c1=k.support_contrast(ids,keys,values,(1,-1,0,1,-1),(0,1,0,0),**options)
    c2=k.support_contrast(ids,keys,values,(0,1,-1,-1,1),(0,0,0,1),**options)
    combined=k.combine_support_contrasts((c1,c2),(1,1))
    cut=k.contrast_cut(combined,label='joint-noise',noise_bits=4)
    check('original y-axis error cancels before its support is charged',combined['dual']==(1,0,-1,0,0) and cut['separate_axis_noise_squared']==(F(2,5),0))
    check('exact outward noise gives a joint product floor',cut['outward_noise_roots']==(F(11,16),0) and cut['cut']==('joint-noise',(0,-1,0,-1),-F(37,16)))
    check('contrast certificate fresh replay',k.verify_contrast_cut(combined,cut,label='joint-noise'))
    separate=[k.contrast_cut(c,label='individual'+str(i),noise_bits=4) for i,c in enumerate((c1,c2))]
    check('combined noise support smaller than separate sum',sum(cut['outward_noise_roots'])<sum(sum(c['outward_noise_roots']) for c in separate))
    vanish=k.combine_support_contrasts((c1,c2),(0,0))
    zero_cut=k.contrast_cut(vanish,label='zero')
    check('zero combination preserves exact zero boundary',zero_cut['cut']==('zero',(0,0,0,0),0))
    for name,replacement in (('observations',{'values':(4,1,0,2,0)}),('RMS',{'axis_rms':(F(1,4),F(1,2))}),('original N',{'sample_count':6}),('keys',{'row_keys':((0,0),(1,0),(3,0),(0,1),(1,1))})):
        raw={**c2,**replacement}
        refuses('contrast combination rejects changed '+name,lambda raw=raw:k.combine_support_contrasts((c1,raw),(1,1)))
    refuses('negative combination weight rejected',lambda:k.combine_support_contrasts((c1,c2),(1,-1)))
    forged={**combined,'source_inequality_verified':True}
    refuses('declared coefficients cannot acquire source provenance',lambda:k.contrast_cut(forged,label='fake'))
    check('all optical and existence conclusions remain unproved',result['source_binding_verified'] is False and result['cut_necessity_verified'] is False and result['actual_optical_exclusion_proved'] is False and result['feasible_existence_proved'] is False and combined['source_inequality_verified'] is False)

    paths=('paper/SHARED_PRODUCT_CONTRACTION_INDEPENDENT_AUDIT_V20_2026_09_27.md','experiments/shared_product_contraction_independent_audit_v20_2026_09_27.py',
        'risley_lattice/shared_product_contraction_v20_2026_09_27.py','paper/SHARED_PRODUCT_CONTRACTION_V20_2026_09_27.md',
        'experiments/shared_product_contraction_v20_2026_09_27.py','experiments/results/universal_attack_2026_09_27/shared_product_contraction_v20.json',
        'risley_lattice/rotor_product_support_v19_2026_09_27.py','risley_lattice/poly_dual.py','risley_lattice/partial_generator_catalog_v14_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_signed_bound_comparisons=comparisons,
        exact_joint_incompatibility_bound='-2',independent_product_box_bound='10',same_shared_distance_retained=True,
        corrected_audit_expectation='The proposal path rounds 8/3 to a dyadic multiplier, so its safe product1 upper exceeds the exact endpoint by2^-42. The exact rational witness attains10/3; no author code defect.',
        source_binding_verified=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/shared_product_contraction_independent_audit_v20.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),independent_signed_bound_comparisons=comparisons)))


if __name__=='__main__':main()
