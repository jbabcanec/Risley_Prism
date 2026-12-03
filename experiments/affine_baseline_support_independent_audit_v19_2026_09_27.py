"""Independent generic corner/noise controls and source-only symbolic replay."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import affine_baseline_support_v19_2026_09_27 as support
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import shared_flat_baseline_v18_2026_09_27 as baseline
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial as P,BoundValue


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refused(name,call):
        try:call()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    # Free unit-circle identities; no physical rotor point is substituted.
    p,h,C,V=S.symbols('p h C V',real=True)
    cp=(1-p*p)/(1+p*p);sp=2*p/(1+p*p)
    co=(1-h*h)/(1+h*h);si=2*h/(1+h*h)
    check('free phase-tangent unit-circle identity',S.cancel(cp*cp+sp*sp-1)==0)
    check('free exact clock rotation identity',S.cancel((co*C-si*V)**2+(si*C+co*V)**2-C*C-V*V)==0)
    check('new direct staircase gains are exactly bound',support.DIRECT_LOWER==(F(59,200),F(6,25),F(8337,88000)) and support.UPPER==(F(11,2),F(11,2),F(6)))
    check('negative distance cannot use positive homogeneity',max(-1,-2)!=-max(1,2))
    # Unrelated dimensionless source with both axis baselines and signed q.
    builder=arithmetic.ExpressionBuilder()
    q=builder.input('q');r=builder.input('r')
    d=builder.input('d');g=builder.input('g');px=builder.input('px');py=builder.input('py')
    dag=builder.freeze({'tx':q,'ty':-q,'cx':r-6*q,'cy':-r+6*q,'xi':q,'negxi':-q})
    affine=('d','g','px','py');rows=((0,0,('xi',)),(2,1,('negxi',)))
    beams=('tx','ty');plates=('cx','cy');lower=((F(1),),(F(1),));upper=((F(2),),(F(2),))
    box={'q':(-2,1),'r':(1,2),'d':(1,3),'g':(-1,2),'px':(-2,4),'py':(-3,1)}
    args=dict(affine_names=affine,row_ids=('left','right'),sample_count=5,axis_rms=(F(1),F(2)))
    dual=(F(1),F(1));values=(F(40),F(40))
    def cert(actual_dag=dag,actual_box=box,rr=rows,ww=dual,ll=lower,uu=upper,yy=values,**extra):
        return support.certify_affine_baseline_support(actual_dag,actual_box,rr,beams,plates,ww,ll,uu,yy,**{**args,**extra})
    def verify(certificate,actual_dag=dag,actual_box=box,rr=rows,ww=dual,ll=lower,uu=upper,yy=values,**extra):
        return support.verify_affine_baseline_support(actual_dag,actual_box,rr,beams,plates,ww,ll,uu,yy,certificate,**{**args,**extra})
    crossing=cert()
    check('distinct uncertain-branch whole generic cell excludes',crossing['excluded'])
    check('sign-crossing max branches remain unresolved',crossing['verified_branch_choices']==((0,),(0,)))
    check('interval support encloses exact crossing maximum',crossing['support_upper']>=11)
    check('both axis RMS budgets retain original N',crossing['separate_axis_noise_squared']==(F(5),F(20)))
    check('fresh generic replay accepts',verify(crossing))
    check('every accepted form encloses all16 corners',all(len(v['corner_upper_bounds'])==16 for v in crossing['variants'] if v['status']=='ready'))
    feasible=cert(yy=(0,0),axis_rms=(0,0))
    check('generic family with an explicit compatible member is retained',not feasible['excluded'])
    # A second generic case makes weight*xi signs definite and opposite.
    signed_box={**box,'q':(1,2)}
    signed_rows=((0,0,('xi',)),(2,1,('xi',)))
    signed_dual=(F(1),F(-1))
    signed=cert(actual_box=signed_box,rr=signed_rows,ww=signed_dual,yy=(100,0),axis_rms=(0,0))
    check('negative dual selects lower gain after weighting',signed['verified_branch_choices']==((1,),(-1,)))
    check('shared two-axis polynomial support upper exact',signed['support_upper']==45 and signed['excluded'])
    check('baseline masses preserve opposite nonzero sources',signed['program']['baseline_masses']==(F(1),F(-1)))
    for limit in (0,15):
        limited=cert(max_corner_calls=limit)
        check('incomplete corner budget unresolved '+str(limit),not limited['excluded'] and limited['corner_calls']==0)
    complete=cert(max_corner_calls=16)
    check('one whole corner form supplies a safe bound',complete['support_upper']>=11 and complete['corner_calls']==16 and len([v for v in complete['variants'] if v['status']=='ready'])==1)
    for interval in ((0,3),(-3,-1)):
        result=cert(actual_box={**box,'d':interval})
        check('nonpositive distance unresolved '+str(interval),not result['excluded'] and result['reason']=='positive_distance_unverified')
    unproved=support.compile_affine_baseline_support(dag,rows,beams,plates,dual,lower,upper,affine_names=affine,row_ids=args['row_ids'],branch_choices=((1,),(1,)))
    check('symbolic branch guess is not a verified proof',unproved['status']=='ready' and unproved['branch_choices_verified'] is False)
    corrupted=deepcopy(crossing);corrupted['verified_branch_choices']=((1,),(1,))
    check('forged branch proof rejected on fresh whole box',not verify(corrupted))
    corrupted=deepcopy(crossing);corrupted['variants'][0]['corner_upper_bounds']=corrupted['variants'][0]['corner_upper_bounds'][:-1]
    check('missing saved corner rejected',not verify(corrupted))
    corrupted=deepcopy(crossing);corrupted['context']['rows']=((False,0,('xi',)),rows[1])
    check('equal bool index alias rejected',corrupted==crossing and not verify(corrupted))
    corrupted=deepcopy(crossing);corrupted['actual_optical_exclusion_proved']=True
    check('generic exclusion cannot be relabeled optical',not verify(corrupted))
    for name,extra in (('sample_count',{'sample_count':6}),('axis_rms',{'axis_rms':(1,1)}),('row_ids',{'row_ids':('right','left')})):
        check('actual generic context rebound '+name,not verify(crossing,**extra))
    check('actual full input box rebound',not verify(crossing,actual_box={**box,'q':(-1,1)}))
    check('actual signed weight vector rebound',not verify(crossing,ww=(1,2)))
    check('actual gain endpoints rebound',not verify(crossing,ll=((F(1,2),),(F(1),))))
    check('actual generic values rebound',not verify(crossing,yy=(41,40)))
    proposal={'row_ids':args['row_ids'],'row_weights':dual,'claimed_support_upper':-10**30,'status':'perfect'}
    proposed=support.certify_affine_baseline_proposal(dag,box,rows,beams,plates,lower,upper,values,proposal,**args)
    check('untrusted proposal score is ignored',proposed==crossing)
    check('fresh proposal verifier binds shared ordered weights',support.verify_affine_baseline_proposal(dag,box,rows,beams,plates,lower,upper,values,proposal,proposed,**args))
    check('changed proposal weights cannot reuse the proof',not support.verify_affine_baseline_proposal(dag,box,rows,beams,plates,lower,upper,values,{**proposal,'row_weights':(2,1)},proposed,**args))
    check('changed proposal row order cannot reuse the proof',not support.verify_affine_baseline_proposal(dag,box,rows,beams,plates,lower,upper,values,{**proposal,'row_ids':('right','left')},proposed,**args))
    refused('changed proposal row ownership rejected',lambda:support.certify_affine_baseline_proposal(dag,box,rows,beams,plates,lower,upper,values,{**proposal,'row_ids':('right','left')},**args))
    # Exact two-axis RMS boundary; still entirely unrelated generic data.
    zero=builder.constant(0)
    zdag=builder.freeze({'tx':zero,'ty':zero,'cx':zero,'cy':zero,'xi':zero,'negxi':zero})
    zbox={**box,'px':(0,0),'py':(0,0)}
    boundary=cert(actual_dag=zdag,actual_box=zbox,ww=(3,4),yy=(1,1),sample_count=4,axis_rms=(F(1,2),F(1,2)))
    check('two nonzero axis noise radicals bind exactly',boundary['gap']==7 and boundary['separate_axis_noise_squared']==(F(9),F(16)))
    check('closed two-axis RMS equality is retained',not boundary['excluded'])
    above=cert(actual_dag=zdag,actual_box=zbox,ww=(3,4),yy=(2,1),sample_count=4,axis_rms=(F(1,2),F(1,2)))
    check('strictly greater than separate radical sum excludes',above['excluded'])
    negative=cert(actual_dag=zdag,actual_box=zbox,ww=(3,4),yy=(-2,-1),sample_count=4,axis_rms=(F(1,2),F(1,2)))
    check('negative gap cannot exclude by squaring',negative['gap']<0 and not negative['excluded'])
    ndag=builder.freeze({'tx':zero,'ty':zero,'cx':zero,'cy':zero,'xi':q,'negxi':-q})
    nc=cert(actual_dag=ndag,actual_box={**signed_box,'px':(0,0),'py':(0,0)},rr=signed_rows,ww=(-2,1),ll=((2,),(2,)),uu=((3,),(3,)),yy=(0,0),axis_rms=(0,0))
    check('two signed rows give negative common distance coefficient',nc['verified_branch_choices']==((-1,),(1,)))
    check('negative shared coefficient selects minimum positive distance',nc['support_upper']==-1 and nc['excluded'])
    # Structural independence is checked, not assumed for arbitrary xi.
    impure=builder.freeze({'tx':q,'ty':-q,'cx':r,'cy':-r,'xi':q*d,'negxi':-q})
    refused('affine-dependent xi rejected',lambda:cert(actual_dag=impure))
    badbeam=builder.freeze({'tx':q+g,'ty':-q,'cx':r,'cy':-r,'xi':q,'negxi':-q})
    refused('affine-dependent beam rejected',lambda:cert(actual_dag=badbeam))
    bad_builder=arithmetic.ExpressionBuilder()
    inp={name:bad_builder.input(name) for name in box}
    hidden=(inp['q']-4).sqrt()
    bad=bad_builder.freeze({'tx':bad_builder.constant(0),'ty':bad_builder.constant(0),'cx':bad_builder.constant(0),'cy':bad_builder.constant(0),'xi':inp['q'],'negxi':-inp['q'],'hidden':0*hidden})
    failed=cert(actual_dag=bad)
    check('canceled original domain failure remains unresolved',not failed['excluded'] and failed['reason'].startswith('source_domain_or_resource:'))
    check('generic scope flags remain false',crossing['source_binding_verified'] is False and crossing['row_qualification_verified'] is False and crossing['actual_optical_exclusion_proved'] is False)

    # Actual-source compilation only. No target or actual parameter value is supplied.
    forbidden=AssertionError('Actual optical numerical call forbidden by independent audit')
    blocked=((support,'certify_affine_baseline_source'),(support,'verify_affine_baseline_source_certificate'),
        (extension,'enclose_extension_coefficients'),(extension,'evaluate_dag'),(extension,'verify_evaluation'),
        (arithmetic,'evaluate_dag'),(arithmetic,'verify_evaluation'),
        (baseline,'certify_all_flat_baseline_source'),(baseline,'verify_all_flat_baseline_certificate'),
        (ReducedTransferGraph,'evaluate'),(ReducedTransferGraph,'witness_from_theta'),(ReducedTransferGraph,'observation_constraints'),(P,'evaluate'))
    with ExitStack() as stack:
        for owner,name in blocked:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        graph=build_reduced_transfer_graph(3);before=flat._fingerprint(graph);keys=((2,0),(0,1))
        compiled=support.compile_affine_baseline_source(graph,row_keys=keys)
        check('actual sparse source compiles with all numerical APIs blocked',compiled['status']=='ready')
        check('source compilation preserves original graph',flat._fingerprint(graph)==before)
        decl=compiled['declaration'];source=compiled['dag']
        check('all18 source inputs and exact grid preserved',source.input_names==flat.INPUT_NAMES and len(source.input_names)==18 and decl['sample_step']==F(1,20) and decl['sample_count']==3)
        check('complete authenticated operation prefix retained',source.nodes[:decl['original_prefix_nodes']]==compiled['carrier']['dag'].nodes)
        check('actual caller rows and physical indices retained',decl['row_keys']==keys and all(item['actual_output_index']==graph.output_indices[item['sample']][item['axis']] for item in decl['original_row_bindings']))
        names=decl['beam_outputs']+decl['plate_outputs']+tuple(n for _,_,ns in decl['rows'] for n in ns)
        dependencies=flat.input_ancestors(source,names)
        check('actual coefficient features independent of every affine input',all(not set(value)&set(support.AFFINE) for value in dependencies.values()))
        check('actual plate expressions retain all three glasses',all({'n1','n2','n3'}<=set(dependencies[name]) for name in decl['plate_outputs']))
        check('actual source uses exact current direct gains',decl['direct_small_output_lower']==support.DIRECT_LOWER and decl['upper']==support.UPPER)
        check('actual native glass bounds not replaced by decimals',all(decl['candidate_input_bounds']['n'+str(j)]==(F(1.3),F(1.8)) for j in (1,2,3)))
        check('actual qualification remains unproved and direct-only',decl['row_qualification_verified'] is False and decl['every_used_row_requires_direct_fifteen_degree_output_qualification'] and not decl['inherited_row_qualification_integrated'])
        check('fresh source replay accepts exact caller mapping',support.verify_affine_baseline_source(graph,compiled,row_keys=keys))
        check('sparse proof cannot self-authorize full request',not support.verify_affine_baseline_source(graph,compiled))
        check('source replay binds caller row ordering',not support.verify_affine_baseline_source(graph,compiled,row_keys=tuple(reversed(keys))))
        narrow=deepcopy(graph);narrow.rational_bounds[5]=(F(-1,5),F(-1,10));narrow.rational_bounds[12]=(60,90)
        narrowed=support.compile_affine_baseline_source(narrow,row_keys=keys)
        check('external flat reference does not broaden nonzero candidate wedge',narrowed['status']=='ready' and narrowed['declaration']['candidate_input_bounds']['a3']==(F(-1,5),F(-1,10)) and narrowed['declaration']['candidate_input_bounds']['d_W']==(60,90))
        badgraph=deepcopy(graph);badgraph.dt=F(1,19)
        check('source exact clock mutation rejected',support.compile_affine_baseline_source(badgraph,row_keys=keys)['status']=='unresolved')
        badgraph=deepcopy(graph);badgraph.priors[10]=replace(badgraph.priors[10],upper=BoundValue('rational',F(9,5)))
        check('source glass prior mutation rejected',support.compile_affine_baseline_source(badgraph,row_keys=keys)['status']=='unresolved')
        corrupt=deepcopy(compiled);corrupt['declaration']['direct_small_output_lower']=(F(1),)*3
        check('source gain claim corruption rejected',not support.verify_affine_baseline_source(graph,corrupt,row_keys=keys))
        corrupt=deepcopy(compiled);corrupt['declaration']['all18_coordinates_retained']=1
        check('source bool integer alias rejected',corrupt==compiled and not support.verify_affine_baseline_source(graph,corrupt,row_keys=keys))
        corrupt=deepcopy(compiled);corrupt['declaration']['exact_feature_factorization']='xi arbitrary'
        check('source feature premise mutation rejected',not support.verify_affine_baseline_source(graph,corrupt,row_keys=keys))
        capped=support.compile_affine_baseline_source(graph,row_keys=keys,max_nodes=1)
        check('source resource failure exposes no partial DAG',capped['status']=='unresolved' and capped['dag'] is None)
        mutated=deepcopy(graph);original_context=support._context
        def change_graph(*a,**kw):
            result=original_context(*a,**kw)
            mutated.rational_bounds[13]=(3,15)
            return result
        with patch.object(support,'_context',side_effect=change_graph):
            changed=support.compile_affine_baseline_source(mutated,row_keys=keys)
        check('source mutation in flight caught by final fingerprint',changed['status']=='unresolved' and changed['dag'] is None and 'changed' in changed['reason'].lower())
        check('symbolic source never claims an optical exclusion',decl['actual_optical_exclusion_proved'] is False and compiled['full18_recovery_proved'] is False)

    paths=('paper/AFFINE_BASELINE_SUPPORT_INDEPENDENT_AUDIT_V19_2026_09_27.md',
        'experiments/affine_baseline_support_independent_audit_v19_2026_09_27.py',
        'risley_lattice/affine_baseline_support_v19_2026_09_27.py','paper/AFFINE_BASELINE_SUPPORT_V19_2026_09_27.md',
        'experiments/affine_baseline_support_v19_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/affine_baseline_support_v19.json',
        'paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py','risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/joint_row_minorant_v15_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        generic_signed_two_axis_support_upper=str(signed['support_upper']),symbolic_source_nodes=compiled['node_count'],
        audit_test_correction='A complete grouped corner form supplies a valid upper bound but need not exclude; an initial test expectation was corrected, without a module or proof change.',
        symbolic_source_samples=3,symbolic_selected_rows=2,all_affine_corners_required=16,
        source_numerical_wrapper_executed=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/affine_baseline_support_independent_audit_v19.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),symbolic_source_nodes=compiled['node_count'])))


if __name__=='__main__':main()
