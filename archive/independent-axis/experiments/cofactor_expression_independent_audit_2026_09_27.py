"""Independent cofactor compiler audit on abstract shared-expression families."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import cofactor_expression_2026_09_27 as cofactor
from risley_lattice import affine_fiber_profile_2026_09_27 as fiber
from risley_lattice.profile_accuracy_bridge_2026_09_27 import problem_from_evaluation

Z=((50,200),(2,15),(-5,5),(-5,5))
MID=(F(125),F(17,2),F(0),F(0))
SUPPORT=tuple(range(5))


def shared_root_fixture(*,bad_sqrt=False,bad_reciprocal=False):
    """Independent family: exact shared-root determinant C=1 over a whole box."""
    b=arithmetic.ExpressionBuilder();x=b.input('x');u=(1+x.square()).sqrt()
    centers=[c+u for c in MID]+[u*sum(MID)+4*u.square()+1]
    if bad_sqrt:
        invalid=b.constant(-1).sqrt();centers[0]=centers[0]+invalid-invalid
    if bad_reciprocal:
        invalid=x.reciprocal();centers[0]=centers[0]+invalid-invalid
    A=[tuple(int(i==j) for j in range(4)) for i in range(4)]+[(u,)*4]
    outputs={};rows=[]
    for i in range(5):
        beta=f'beta{i}';names=tuple(f'a{i}_{j}' for j in range(4))
        outputs[beta]=-centers[i]
        for name,value in zip(names,A[i]):outputs[name]=value
        rows.append((beta,names))
    return b.freeze(outputs),tuple(rows)


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError):return True
        return False
    dag,rows=shared_root_fixture();targets=(0,)*5;noise=(0,)*5
    program=cofactor.compile_cofactor_program(dag,rows,targets,noise,Z,SUPPORT)
    whole=cofactor.evaluate_cofactor_program(dag,{'x':(-1,1)},rows,targets,noise,Z,SUPPORT,compiled=program,bits=96)
    check('shared nonpolynomial atom compiles exactly',program['status']=='ready'
          and program['polynomials']['center']==(((),F(1)),))
    check('whole shared-root family has exact positive determinant one',whole['positive_surplus']==(1,1)
          and whole['negative_surplus']==(-1,-1) and whole['verdict']=='excluded')
    check('source nodes and all outputs preserved literally',program['dag'].nodes[:len(dag.nodes)]==dag.nodes
          and program['dag'].outputs[:len(dag.outputs)]==dag.outputs)
    check('whole-box evaluation and actual source replay',cofactor.verify_cofactor_evaluation(
          dag,{'x':(-1,1)},rows,targets,noise,Z,SUPPORT,whole,bits=96))
    check('root domains are not algebraically invented',any(n.op=='sqrt' for n in program['dag'].nodes[:len(dag.nodes)]))
    point=arithmetic.evaluate_dag(program['dag'],{'x':0},bits=96)
    check('independent point cofactors match four minus-one and one plus-one',
          tuple(point['output_intervals'][n] for n in cofactor.OUTPUT_NAMES['cofactors'])==((-1,-1),)*4+((1,1),))
    reversed_support=(1,0,2,3,4)
    reversed_result=cofactor.evaluate_cofactor_program(dag,{'x':(-1,1)},rows,targets,noise,Z,reversed_support)
    check('odd support permutation exchanges complete orientations',reversed_result['positive_surplus']==(-1,-1)
          and reversed_result['negative_surplus']==(1,1) and reversed_result['verdict']=='excluded')

    source_eval=arithmetic.evaluate_dag(dag,{'x':(-1,1)},bits=96)
    extracted=problem_from_evaluation(dag,{'x':(-1,1)},source_eval,rows,targets,Z)
    independent=fiber.profile_interval_fiber(extracted['problem'],max_total_pivots=1024)
    check('independent coefficient LP misses shared-root contradiction',independent['lower_bound']==0)
    zz=tuple(c+1 for c in MID);ratio=F(277,275)
    chosen_beta=tuple(-z for z in zz)+(-F(277,2),)
    chosen_A=tuple(tuple(F(int(i==j)) for j in range(4)) for i in range(4))+((ratio,)*4,)
    p=extracted['problem']
    check('explicit independent-coefficient zero-residual witness fits native Z',
          all(lo<=z<=hi for z,(lo,hi) in zip(zz,Z)) and all(
          p['beta'][i][0]<=chosen_beta[i]<=p['beta'][i][1]
          and all(lo<=v<=hi for v,(lo,hi) in zip(chosen_A[i],p['matrix'][i]))
          and chosen_beta[i]+sum(a*z for a,z in zip(chosen_A[i],zz))==0 for i in range(5)))
    check('relaxed shared column value is exactly inside root range',1<=ratio and ratio*ratio<2)
    threshold=cofactor.evaluate_cofactor_program(dag,{'x':(-1,1)},rows,targets,noise,Z,SUPPORT,profile_threshold=F(1,10))
    check('deterministic threshold propagated through same-root cofactors',threshold['positive_surplus'][0]>F(3,10)
          and threshold['verdict']=='excluded')
    prior=cofactor.compile_cofactor_program(dag,rows,targets,noise,Z,(0,5,6,7,8),profile_threshold=F(1,10))
    check('threshold added to optical radius only',prior['polynomials']['radii']==tuple(
          (((),x),) for x in (F(1,10),F(75),F(13,2),F(5),F(5))))

    formal=cofactor.compile_cofactor_program(dag,rows,None,None,Z,SUPPORT,formal_data=True)
    check('formal targets and allowances stay uninstantiated at compilation',
          formal['context']['targets'] is None and formal['context']['allowances'] is None
          and len(formal['dag'].input_names)==11)
    formal_inputs={'x':(-1,1)}
    formal_inputs.update({name:0 for name in formal['context']['formal_target_inputs']})
    formal_inputs.update({name:0 for name in formal['context']['formal_allowance_inputs']})
    formal_eval=cofactor.evaluate_cofactor_program(dag,formal_inputs,rows,None,None,Z,SUPPORT,
          compiled=formal,formal_data=True)
    check('generic formal-data evaluation matches concrete zero data',formal_eval['positive_surplus']==(1,1))
    negative_inputs=dict(formal_inputs);negative_inputs[formal['context']['formal_allowance_inputs'][0]]=(-1,0)
    bad_allowance=cofactor.evaluate_cofactor_program(dag,negative_inputs,rows,None,None,Z,SUPPORT,
          compiled=formal,formal_data=True)
    check('negative formal allowance prevents any exclusion',bad_allowance['verdict']=='unresolved'
          and bad_allowance['reason']=='formal_allowance_not_nonnegative' and bad_allowance['evaluation'] is None)
    check('negative concrete allowance rejected',rejects(lambda:cofactor.compile_cofactor_program(
          dag,rows,targets,(-1,0,0,0,0),Z,SUPPORT)))

    fallback=cofactor.compile_cofactor_program(dag,rows,targets,noise,Z,SUPPORT,max_source_terms=1)
    fallback_eval=cofactor.evaluate_cofactor_program(dag,{'x':0},rows,targets,noise,Z,SUPPORT,compiled=fallback)
    check('source expansion cap retains exact source atoms',fallback['status']=='ready'
          and len(fallback['source_atom_fallbacks'])>0
          and fallback['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('source-atom fallback agrees at independent exact rational point',fallback_eval['positive_surplus']==(1,1))
    for name,options in (('term',dict(max_terms=0)),('work',dict(max_polynomial_operations=0)),
                         ('node',dict(max_nodes=len(dag.nodes)))):
        failed=cofactor.compile_cofactor_program(dag,rows,targets,noise,Z,SUPPORT,**options)
        check(name+' cap exposes no partial cofactor program',failed['status']=='unresolved'
              and failed['dag'] is None and failed['polynomials'] is None)
        check(name+' failure replays from actual context',cofactor.verify_cofactor_program(
              dag,rows,targets,noise,Z,SUPPORT,failed))

    for label,options in (('sqrt',dict(bad_sqrt=True)),('reciprocal',dict(bad_reciprocal=True))):
        bad_dag,bad_rows=shared_root_fixture(**options)
        canceled=cofactor.compile_cofactor_program(bad_dag,bad_rows,targets,noise,Z,SUPPORT)
        evaluated=cofactor.evaluate_cofactor_program(bad_dag,{'x':0},bad_rows,targets,noise,Z,SUPPORT,compiled=canceled)
        check('canceled '+label+' expression still has collected determinant one',
              canceled['polynomials']['center']==(((),F(1)),))
        check('canceled '+label+' domain remains in unchanged source prefix',
              canceled['dag'].nodes[:len(bad_dag.nodes)]==bad_dag.nodes
              and evaluated['status']=='unresolved' and evaluated['verdict']=='unresolved')

    zeros=arithmetic.ExpressionBuilder();zero_dag=zeros.freeze({'zero':0})
    zero_rows=(('zero',('zero',)*4),)*5
    zero_program=cofactor.compile_cofactor_program(zero_dag,zero_rows,targets,noise,Z,SUPPORT)
    zero_result=cofactor.evaluate_cofactor_program(zero_dag,{},zero_rows,targets,noise,Z,SUPPORT,compiled=zero_program)
    check('rank-zero optical support stays vacuous and unresolved',zero_result['positive_surplus']==(0,0)
          and zero_result['negative_surplus']==(0,0) and zero_result['verdict']=='unresolved')
    augmented=cofactor.evaluate_cofactor_program(zero_dag,{},zero_rows,(1,0,0,0,0),noise,Z,(0,5,6,7,8))
    check('native identity augmentation recovers smaller zero-row circuit',augmented['positive_surplus']==(1,1)
          and augmented['verdict']=='excluded')
    for label,field,value in (('center polynomial','polynomials',None),
                             ('source scope','source_domain_preserved',False),
                             ('rank feasibility','feasibility_proved',True)):
        corrupt=deepcopy(program);corrupt[field]=value
        corrupt['program_fingerprint']=cofactor._hash({k:v for k,v in corrupt.items() if k!='program_fingerprint'})
        check('self-hashed compiler corruption rejected '+label,not cofactor.verify_cofactor_program(
              dag,rows,targets,noise,Z,SUPPORT,corrupt))
    check('changed target context rejected',not cofactor.verify_cofactor_program(dag,rows,(1,0,0,0,0),noise,Z,SUPPORT,program))
    check('changed support order rejected',not cofactor.verify_cofactor_program(dag,rows,targets,noise,Z,reversed_support,program))
    check('changed allowance threshold rejected',not cofactor.verify_cofactor_program(dag,rows,targets,noise,Z,SUPPORT,program,profile_threshold=F(1,10)))
    check('changed actual input cell rejected',not cofactor.verify_cofactor_evaluation(
          dag,{'x':(0,1)},rows,targets,noise,Z,SUPPORT,whole,bits=96))
    check('selected support result claims neither feasibility nor physical existence',
          whole['selected_support_only'] and not whole['feasibility_proved'] and not whole['physical_existence_proved'])

    sources=('risley_lattice/cofactor_expression_2026_09_27.py',
        'paper/COFACTOR_EXPRESSION_2026_09_27.md',
        'paper/COFACTOR_EXPRESSION_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/cofactor_expression_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_shared_root_whole_box_surplus='1',independent_coefficient_LP_lower='0',
        optical_records=0,optical_states=0,optical_DAG_evaluations=0,
        physical_existence_claimed=False,whole_family_is_abstract=True,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
            for p in sources if (ROOT/p).exists()})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_expression_independent_audit.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent cofactor expression checks; generic DAGs only')


if __name__=='__main__':main()
