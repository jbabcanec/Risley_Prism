"""Independent cofactor algebra and source audit; no optical evaluation."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import cofactor_expression_2026_09_27 as co
from risley_lattice import optical_cofactor_2026_09_27 as optical
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph

Z=((50,200),(2,15),(-5,5),(-5,5))


def affine_dag(builder,betas,matrix,extra=None):
    outputs={} if extra is None else dict(extra);rows=[]
    for i,(beta,A) in enumerate(zip(betas,matrix)):
        bn=f'beta:{i}';an=tuple(f'A:{i}:{j}' for j in range(4))
        outputs[bn]=beta;outputs.update(zip(an,A));rows.append((bn,an))
    return builder.freeze(outputs),tuple(rows)


def fixture(kind):
    b=ar.ExpressionBuilder();x=b.input('abstract_x')
    if kind=='sqrt_square':f=x.square().sqrt();box={'abstract_x':(F(-1),F(-1))}
    elif kind=='clip':f=b.clip(x,-1,1);box={'abstract_x':(-2,2)}
    elif kind=='reciprocal':f=x.reciprocal();box={'abstract_x':(1,2)}
    else:f=x;box={'abstract_x':(-1,1)}
    betas=(-125,-125*f-F(17,2),0,-F(17,2),0)
    matrix=((1,0,1,0),(f,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1))
    dag,rows=affine_dag(b,betas,matrix)
    return dag,rows,box


def main():
    checks=[]
    def check(label,value):
        assert value,label;checks.append(label)
    target=(0,1,0,0,0);eta=(F(1,8),)*5;support=tuple(range(5))
    abstract_results=[]
    for kind in ('input','sqrt_square','clip','reciprocal'):
        dag,rows,box=fixture(kind)
        program=co.compile_cofactor_program(dag,rows,target,eta,Z,support)
        check('whole C cancels to one over a shared abstract '+kind,
              program['status']=='ready' and program['polynomials']['center']==(((),F(1)),))
        check('all original domain nodes remain an unchanged prefix '+kind,
              program['dag'].nodes[:len(dag.nodes)]==dag.nodes
              and program['dag'].outputs[:len(dag.outputs)]==dag.outputs)
        result=co.evaluate_cofactor_program(dag,box,rows,target,eta,Z,support,compiled=program)
        check('correlated generic scalar excludes the entire abstract box '+kind,
              result['status']=='ready' and result['verdict']=='excluded'
              and result['positive_surplus'][0]>0)
        check('generic scalar result freshly replays '+kind,
              co.verify_cofactor_evaluation(dag,box,rows,target,eta,Z,support,result))
        if kind=='sqrt_square':
            check('sqrt of square is not simplified to signed input',
                  result['evaluation']['output_intervals']['cofactor:v:0']==(F(-1),F(-1)))
        abstract_results.append((dag,rows,box,program,result))
    dag,rows,box,program,result=abstract_results[0]
    flipped=(1,0,2,3,4)
    odd=co.evaluate_cofactor_program(dag,box,rows,target,eta,Z,flipped)
    check('odd support permutation exchanges signed surplus gates',
          odd['evaluation']['output_intervals']['cofactor:C']==(-1,-1)
          and odd['positive_surplus']==result['negative_surplus']
          and odd['negative_surplus']==result['positive_surplus'])
    shifted=co.compile_cofactor_program(dag,rows,(0,F(17,16),0,0,0),eta,Z,support)
    check('an uncancelled rational target perturbation survives normalization',
          shifted['polynomials']['center']==(((),F(17,16)),))

    # Undefined original reciprocal domains cannot disappear with cancellation.
    b=ar.ExpressionBuilder();x=b.input('abstract_x');poison=x.reciprocal()
    bad_domain,one_row=affine_dag(b,(0,),((1,0,0,0),),{'original_domain':poison})
    domain_result=co.evaluate_cofactor_program(bad_domain,{'abstract_x':0},one_row,(300,),(0,),Z,support)
    check('a canceled or unused original reciprocal domain is preserved',
          domain_result['status']=='unresolved' and domain_result['verdict']=='unresolved'
          and domain_result['reason']=='denominator_interval_contains_zero')

    # Prior identity rows are necessary even when every optical row has rank0.
    b=ar.ExpressionBuilder();rankzero,rankrows=affine_dag(b,(0,)*5,((0,0,0,0),)*5)
    zero=co.evaluate_cofactor_program(rankzero,{},rankrows,(1,)*5,eta,Z,support)
    check('rank-deficient five-optical support remains literally vacuous',
          zero['status']=='ready' and zero['positive_surplus']==(0,0)
          and zero['negative_surplus']==(0,0) and zero['verdict']=='unresolved')
    augmented=co.evaluate_cofactor_program(rankzero,{},rankrows,(1,)*5,eta,Z,(0,5,6,7,8))
    check('identity augmentation recovers the smaller inconsistent circuit',
          augmented['status']=='ready' and augmented['positive_surplus']==(F(7,8),F(7,8))
          and augmented['verdict']=='excluded')
    b=ar.ExpressionBuilder();prior_dag,prior_rows=affine_dag(b,(0,),((1,0,0,0),))
    prior=co.compile_cofactor_program(prior_dag,prior_rows,(300,),(0,),Z,support,profile_threshold=4)
    check('threshold widens only optical bands and preserves native prior radii',
          prior['polynomials']['radii']==tuple((((),v),) for v in (F(4),F(75),F(13,2),F(5),F(5))))
    prior_result=co.evaluate_cofactor_program(prior_dag,{},prior_rows,(300,),(0,),Z,support,
                                             profile_threshold=4,compiled=prior)
    check('native box circuit produces the exact abstract surplus',
          prior_result['positive_surplus']==(F(96),F(96)))

    # Algebraic controls with free source-pattern variables; no optical q.
    b=ar.ExpressionBuilder();bx=b.input('free_bx');by=b.input('free_by')
    betas=[];matrix=[]
    for i,axis in enumerate((0,0,0,1,1)):
        T,J,K,H=(b.input(f'free_{name}_{i}') for name in ('T','J','K','H'))
        betas.append(6*(bx if axis==0 else by)*K+3*H)
        matrix.append((T,J,K if axis==0 else 0,K if axis==1 else 0))
    pattern,pattern_rows=affine_dag(b,betas,matrix)
    pattern_program=co.compile_cofactor_program(pattern,pattern_rows,None,None,Z,support,formal_data=True)
    check('free five-optical-row pattern compiles with symbolic targets',pattern_program['status']=='ready')
    check('both explicit beam-offset atoms cancel before any enclosure',
          all(bx.index not in mon and by.index not in mon for mon,c in pattern_program['polynomials']['center']))
    one=co.compile_cofactor_program(pattern,(pattern_rows[0],),None,None,Z,support,formal_data=True)
    K0=dict(pattern.outputs)[pattern_rows[0][1][2]]
    check('source-prior support retains the exact direct beam contribution',
          dict(one['polynomials']['center']).get(tuple(sorted((bx.index,K0))))==F(-6))
    small=co.compile_cofactor_program(dag,rows,target,eta,Z,support,max_polynomial_operations=0)
    check('polynomial resource exhaustion returns no partial certificate',
          small['status']=='unresolved' and small['dag'] is None)
    bad=deepcopy(program);bad['polynomials']['center']=(((),F(99)),)
    check('reported normalized polynomial corruption is rejected',
          not co.verify_cofactor_program(dag,rows,target,eta,Z,support,bad))

    # Actual optical construction remains purely symbolic, including y and eta.
    forbidden=AssertionError('Optical numerical evaluation is forbidden')
    with patch.object(ar,'evaluate_dag',side_effect=forbidden), \
         patch.object(ar,'verify_evaluation',side_effect=forbidden), \
         patch.object(optical,'evaluate_dag',side_effect=forbidden), \
         patch.object(optical,'enclose_optical_cofactor',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(3);original=extension._fingerprint(graph)
        keys=((0,0),(1,0),(2,0),(0,1),(1,1))
        actual=optical.compile_optical_cofactor(graph,support,row_keys=keys)
        check('actual optical cofactor compiles without instantiated data',
              actual['status']=='ready' and actual['program']['context']['formal_data'] is True
              and actual['program']['context']['targets'] is None
              and actual['program']['context']['allowances'] is None)
        check('actual source and caller row support replay',
              optical.verify_optical_cofactor(graph,actual,support,row_keys=keys))
        check('actual source keeps every native affine range and physical coordinate',
              actual['declaration']['affine_bounds']==Z
              and actual['declaration']['all18_parameters_retained'] is True
              and actual['declaration']['physical_existence_proved'] is False)
        inputs={n.value:i for i,n in enumerate(actual['program']['dag'].nodes) if n.op=='input'}
        check('actual optical all-optical circuit cancels direct beam offsets',
              all(inputs['b_x'] not in mon and inputs['b_y'] not in mon
                  for mon,c in actual['program']['polynomials']['center']))
        formal_targets={inputs[name] for name in actual['declaration']['formal_target_names']}
        check('actual optical cancellation has nonzero cofactors and formal target dependence',
              any(actual['program']['polynomials']['cofactors'])
              and any(formal_targets.intersection(mon)
                      for mon,c in actual['program']['polynomials']['center']))
        single_keys=((1,0),)
        native_prior=optical.compile_optical_cofactor(graph,support,row_keys=single_keys,profile_threshold=F(1,8))
        check('actual sparse support binds one observation and four native priors',
              native_prior['status']=='ready'
              and tuple(v['kind'] for v in native_prior['declaration']['support_bindings'])
                  ==('optical','native_prior','native_prior','native_prior','native_prior'))
        src=native_prior['source'];out=dict(src['dag'].outputs)
        bx_index=next(i for i,n in enumerate(src['dag'].nodes) if n.op=='input' and n.value=='b_x')
        K_index=out[src['declaration']['row_bindings'][0]['matrix'][2]]
        check('actual source-prior circuit preserves the direct beam term',
              dict(native_prior['program']['polynomials']['center']).get(tuple(sorted((bx_index,K_index))))==F(-6))
        check('actual prior radii stay fixed when a threshold is supplied',
              native_prior['program']['polynomials']['radii'][1:]
                  ==tuple((((),v),) for v in (F(75),F(13,2),F(5),F(5))))
        check('caller-owned row order and support cannot be silently changed',
              not optical.verify_optical_cofactor(graph,actual,support,row_keys=tuple(reversed(keys)))
              and not optical.verify_optical_cofactor(graph,actual,flipped,row_keys=keys))
        check('caller-owned threshold is part of the actual scalar program',
              optical.verify_optical_cofactor(graph,native_prior,support,row_keys=single_keys,profile_threshold=F(1,8))
              and not optical.verify_optical_cofactor(graph,native_prior,support,row_keys=single_keys))
        data_mode=optical.compile_optical_cofactor(graph,support,row_keys=single_keys,data_radius=50)
        check('data mode remains formal and binds its precise agreement premise',
              data_mode['status']=='ready' and data_mode['declaration']['data_cap_verified'] is False
              and optical.verify_optical_cofactor(graph,data_mode,support,row_keys=single_keys,data_radius=50)
              and not optical.verify_optical_cofactor(graph,data_mode,support,row_keys=single_keys))
        for broken in ((0,0,1,2,3),(0,1,2,3,True),(0,1,2,3,99)):
            check('invalid actual augmented support is unresolved '+str(broken),
                  optical.compile_optical_cofactor(graph,broken,row_keys=single_keys)['status']=='unresolved')
        for kind in ('output','equation','prior'):
            changed=deepcopy(graph)
            if kind=='output':changed.output_indices[0]=list(reversed(changed.output_indices[0]))
            elif kind=='equation':changed.equalities.pop(0)
            else:changed.priors.pop()
            check('changed actual source is rejected '+kind,
                  optical.compile_optical_cofactor(changed,support,row_keys=single_keys)['status']=='unresolved')
        corrupted=deepcopy(actual);corrupted['declaration']['support_bindings']=()
        check('forged augmented row association is rejected',
              not optical.verify_optical_cofactor(graph,corrupted,support,row_keys=keys))
        check('all symbolic compilation preserves the source graph',extension._fingerprint(graph)==original)

    paths=('risley_lattice/optical_cofactor_2026_09_27.py',
           'risley_lattice/cofactor_expression_2026_09_27.py',
           'risley_lattice/center_extension_compiler_2026_09_27.py',
           'risley_lattice/center_expression_arithmetic_2026_09_27.py',
           'paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md',
           'paper/OPTICAL_COFACTOR_COMPILER_2026_09_27.md',
           'paper/COFACTOR_EXPRESSION_2026_09_27.md',
           'paper/COFACTOR_SOURCE_INDEPENDENT_AUDIT_2026_09_27.md',
           'experiments/cofactor_source_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_cofactor_audit=True,
                actual_optical_programs_evaluated=0,optical_states=0,optical_observations=0,
                optical_forward_calls=0,optical_graph_contractions=0,
                generic_algebra_controls_only=True,actual_optical_compilation_is_formal_data_only=True,
                full18_recovery_claimed=False,selected_support_completeness_claimed=False,
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target_file=ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_source_independent_audit.json'
    target_file.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent cofactor/source checks; no optical evaluation')


if __name__=='__main__':main()
