"""Abstract correlated DAG controls; no numerical optical expression or data."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from itertools import permutations,product
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import cofactor_expression_2026_09_27 as cofactor
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import affine_fiber_profile_2026_09_27 as fiber
from risley_lattice.profile_accuracy_bridge_2026_09_27 import problem_from_evaluation
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice import center_extension_compiler_2026_09_27 as optical_compiler

Z=((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5)))
Y=(F(0),F(1),F(0),F(0),F(0));ETA=(F(1,8),)*5;SUPPORT=tuple(range(5))


def fixture(*,nonlinear=False,beam=False,perturb=0,canceled_reciprocal=False):
    b=arithmetic.ExpressionBuilder();q=b.input('q')
    x=b.clip(b.maximum(0,q).sqrt(),0,1) if nonlinear else q
    A=((1,0,1,0),(x,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1))
    beta=[-125,-125*x-F(17,2),0,-F(17,2),0]
    beta[1]=beta[1]+F(perturb)*q.square()
    if canceled_reciprocal:
        inverse=q.reciprocal();beta[1]=beta[1]+inverse-inverse
    if beam:
        bx,by=b.input('bx'),b.input('by')
        beta=[bb+6*bx*row[2]+6*by*row[3] for bb,row in zip(beta,A)]
    out={};rows=[]
    for i in range(5):
        bn=f'beta:{i}';an=tuple(f'A:{i}:{j}' for j in range(4));out[bn]=beta[i]
        for name,value in zip(an,A[i]):out[name]=value
        rows.append((bn,an))
    return b.freeze(out),tuple(rows)


def determinant(M):
    n=len(M);answer=F(0)
    for p in permutations(range(n)):
        sign=(-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))
        value=F(sign)
        for i,j in enumerate(p):value*=M[i][j]
        answer+=value
    return answer


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False
    forbidden=AssertionError('No optical graph, state, record, evaluation or contraction permitted')
    with ExitStack() as stack:
        for owner,names in ((ReducedTransferGraph,('__init__','evaluate','witness_from_theta','observation_constraints','output')),
                            (PolynomialContractorNetwork,('contract',)),
                            (optical_compiler,('compile_center_extension','enclose_extension_coefficients','verify_extension_enclosure','evaluate_dag'))):
            for name in names:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        dag,rows=fixture()
        p=cofactor.compile_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT)
        check('whole source DAG remains an unchanged prefix',p['dag'].nodes[:len(dag.nodes)]==dag.nodes)
        check('all original named outputs remain unchanged',p['dag'].outputs[:len(dag.outputs)]==dag.outputs)
        check('Sept17 cancellation collects entire C exactly to one',p['polynomials']['center']==(((),F(1)),))
        check('generic program freshly replays',cofactor.verify_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT,p))
        result=cofactor.evaluate_cofactor_program(dag,{'q':(-1,1)},rows,Y,ETA,Z,SUPPORT,compiled=p,bits=64)
        check('whole-interval Sept17 surplus is at least 1/4',result['positive_surplus'][0]==F(1,4) and result['verdict']=='excluded')
        check('opposite orientation retained',result['negative_surplus'][1]<0)
        check('generic evaluation replay binds actual q box',cofactor.verify_cofactor_evaluation(dag,{'q':(-1,1)},rows,Y,ETA,Z,SUPPORT,result,bits=64))
        check('replay rejects a different caller input box',not cofactor.verify_cofactor_evaluation(dag,{'q':(0,1)},rows,Y,ETA,Z,SUPPORT,result,bits=64))
        check('replay rejects a different expected precision',not cofactor.verify_cofactor_evaluation(dag,{'q':(-1,1)},rows,Y,ETA,Z,SUPPORT,result,bits=128))
        check('exclusion makes no existence or feasibility claim',not result['physical_existence_proved'] and not result['feasibility_proved'])
        source_evaluation=arithmetic.evaluate_dag(dag,{'q':(-1,1)},bits=64)
        extracted=problem_from_evaluation(dag,{'q':(-1,1)},source_evaluation,rows,Y,Z,ETA)
        independent=fiber.profile_interval_fiber(extracted['problem'],max_total_pivots=1024)
        check('independent coefficient interval LP cannot exclude this family',independent['lower_bound']==0)
        # Explicit coefficient-realization witness in the independently relaxed box.
        zz=(F(125),F(17,2),F(0),F(0));chosen_b=(-125,-F(15,2),0,-F(17,2),0)
        chosen_A=((1,0,1,0),(0,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1))
        ip=extracted['problem']
        check('zero-residual independent-row explanation lies in interval family',all(
            ip['beta'][i][0]<=chosen_b[i]<=ip['beta'][i][1] and
            all(lo<=v<=hi for (lo,hi),v in zip(ip['matrix'][i],chosen_A[i])) and
            chosen_b[i]+sum(a*z for a,z in zip(chosen_A[i],zz))==Y[i] for i in range(5)))

        for qvalue in (F(-1),F(-1,3),F(0),F(1,2),F(1)):
            value=arithmetic.evaluate_dag(p['dag'],{'q':qvalue},bits=96)
            A=((1,0,1,0),(qvalue,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1))
            beta=(-125,-125*qvalue-F(17,2),0,-F(17,2),0)
            v=tuple((-1)**i*determinant(A[:i]+A[i+1:]) for i in range(5))
            center=sum(a*(y-b) for a,y,b in zip(v,Y,beta))
            check('independent exact determinant and left kernel '+str(qvalue),
                all(sum(v[i]*A[i][j] for i in range(5))==0 for j in range(4)) and center==1 and
                all(value['output_intervals'][name][0]<=a<=value['output_intervals'][name][1] for name,a in zip(cofactor.OUTPUT_NAMES['cofactors'],v)))
        odd=(1,0,2,3,4)
        reversed_result=cofactor.evaluate_cofactor_program(dag,{'q':(-1,1)},rows,Y,ETA,Z,odd)
        check('odd support permutation swaps signed surplus orientations',reversed_result['positive_surplus']==result['negative_surplus'] and reversed_result['negative_surplus']==result['positive_surplus'])
        perturbed,pr=fixture(perturb=F(1,4))
        perturb_result=cofactor.evaluate_cofactor_program(perturbed,{'q':(-1,1)},pr,Y,ETA,Z,SUPPORT)
        check('uncanceled quadratic perturbation is retained',perturb_result['compiled']['polynomials']['center']==(((),F(1)),((0,0),-F(1,4))))
        check('zero surplus boundary does not exclude',perturb_result['positive_surplus'][0]==0 and perturb_result['verdict']=='unresolved')

        nonlinear,nr=fixture(nonlinear=True)
        np=cofactor.compile_cofactor_program(nonlinear,nr,Y,ETA,Z,SUPPORT)
        nv=cofactor.evaluate_cofactor_program(nonlinear,{'q':(0,1)},nr,Y,ETA,Z,SUPPORT,compiled=np)
        check('shared nonlinear DAG atom still cancels before enclosure',np['polynomials']['center']==(((),F(1)),) and nv['verdict']=='excluded')
        check('nonpolynomial source nodes retain exact indices',np['dag'].nodes[:len(nonlinear.nodes)]==nonlinear.nodes)
        beam,br=fixture(beam=True)
        bp=cofactor.compile_cofactor_program(beam,br,Y,ETA,Z,SUPPORT)
        beam_ids={i for i,n in enumerate(beam.nodes) if n.op=='input' and n.value in ('bx','by')}
        check('all-observation direct beam column shifts cancel in C',all(not beam_ids.intersection(mon) for mon,c in bp['polynomials']['center']))
        b=arithmetic.ExpressionBuilder();bx=b.input('beam');single=b.freeze({'beta':6*bx,'one':1,'zero':0})
        sr=(('beta',('zero','zero','one','zero')),)
        sp=cofactor.compile_cofactor_program(single,sr,(0,),(0,),Z,SUPPORT)
        check('identity-augmented source beam term survives',sp['polynomials']['center']==(((0,),F(-6)),))
        sv=cofactor.evaluate_cofactor_program(single,{'beam':(1,2)},sr,(0,),(0,),Z,SUPPORT,compiled=sp)
        check('one row and four exact prior bands exclude outside native source',sv['negative_surplus'][0]==1 and sv['verdict']=='excluded')
        st=cofactor.compile_cofactor_program(single,sr,(0,),(F(1,4),),Z,SUPPORT,profile_threshold=F(1,2))
        check('threshold adds only to observation allowance',st['polynomials']['radii']==tuple((((),e),) for e in (F(3,4),F(75),F(13,2),F(5),F(5))))

        # Entire original source domain survives algebraic cancellation.
        singular,sr=fixture(canceled_reciprocal=True)
        singular_program=cofactor.compile_cofactor_program(singular,sr,Y,ETA,Z,SUPPORT)
        check('canceled reciprocal may disappear from C polynomial only',singular_program['polynomials']['center']==(((),F(1)),))
        bad=cofactor.evaluate_cofactor_program(singular,{'q':0},sr,Y,ETA,Z,SUPPORT,compiled=singular_program)
        check('canceled reciprocal domain remains unresolved at zero',bad['status']=='unresolved' and bad['verdict']=='unresolved' and bad['reason']=='denominator_interval_contains_zero')
        b=arithmetic.ExpressionBuilder();xx=b.input('x');inv=xx.reciprocal()
        raw=b.freeze({'beta':xx*inv,'zero':0});rr=(('beta',('zero',)*4),)
        raw_program=cofactor.compile_cofactor_program(raw,rr,(0,),(0,),Z,SUPPORT)
        check('x times reciprocal x is not symbolically reduced to one',raw_program['polynomials']['center']==(((xx.index,inv.index),F(-1)),))
        flat=arithmetic.ExpressionBuilder();fd=flat.freeze({'zero':0});fr=(('zero',('zero',)*4),)*5
        rankzero=cofactor.evaluate_cofactor_program(fd,{},fr,Y,ETA,Z,SUPPORT)
        check('rank-deficient selected rows give a vacuous retained branch',rankzero['positive_surplus']==(0,0) and rankzero['negative_surplus']==(0,0) and rankzero['verdict']=='unresolved')

        formal=cofactor.compile_cofactor_program(dag,rows,None,None,Z,SUPPORT,formal_data=True)
        check('formal targets and allowances remain uninstantiated',formal['context']['targets'] is None and formal['context']['allowances'] is None)
        check('formal compiler appends all named data inputs',formal['dag'].input_names==dag.input_names+formal['context']['formal_target_inputs']+formal['context']['formal_allowance_inputs'])
        formal_inputs={'q':(-1,1)}
        formal_inputs.update(zip(formal['context']['formal_target_inputs'],Y));formal_inputs.update(zip(formal['context']['formal_allowance_inputs'],ETA))
        fv=cofactor.evaluate_cofactor_program(dag,formal_inputs,rows,None,None,Z,SUPPORT,compiled=formal,formal_data=True)
        check('formal generic data binding gives the same certified surplus',fv['positive_surplus']==result['positive_surplus'] and fv['verdict']=='excluded')
        check('formal generic evaluation freshly replays',cofactor.verify_cofactor_evaluation(dag,formal_inputs,rows,None,None,Z,SUPPORT,fv,formal_data=True))
        invalid=dict(formal_inputs);invalid[formal['context']['formal_allowance_inputs'][0]]=(-1,1)
        invalid_result=cofactor.evaluate_cofactor_program(dag,invalid,rows,None,None,Z,SUPPORT,compiled=formal,formal_data=True)
        check('formal negative allowance premise fails without exclusion',invalid_result['reason']=='formal_allowance_not_nonnegative' and invalid_result['evaluation'] is None and invalid_result['verdict']=='unresolved')
        check('formal mode rejects concrete placeholder data',rejects(lambda:cofactor.compile_cofactor_program(dag,rows,Y,None,Z,SUPPORT,formal_data=True)))

        for name,options in (('nodes',dict(max_nodes=0)),('operations',dict(max_polynomial_operations=0)),
                             ('terms',dict(max_terms=0)),('degree',dict(max_degree=0)),('coefficient bits',dict(max_rational_bits=1))):
            capped=cofactor.compile_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT,**options)
            check('compile cap gives no partial program '+name,capped['status']=='unresolved' and capped['dag'] is None and capped['polynomials'] is None)
            check('compile cap status freshly replays '+name,cofactor.verify_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT,capped))
        fallback=cofactor.compile_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT,max_source_terms=1)
        check('source expansion cap keeps exact atoms instead of truncation',fallback['status']=='ready' and bool(fallback['source_atom_fallbacks']) and fallback['dag'].nodes[:len(dag.nodes)]==dag.nodes)
        fvalue=cofactor.evaluate_cofactor_program(dag,{'q':F(1,2)},rows,Y,ETA,Z,SUPPORT,compiled=fallback)
        check('source atom fallback retains correct point C',fvalue['evaluation']['output_intervals']['cofactor:C']==(1,1))
        capped_eval=cofactor.evaluate_cofactor_program(dag,{'q':(-1,1)},rows,Y,ETA,Z,SUPPORT,compiled=p,max_operations=1)
        check('arithmetic cap retains box and no surplus',capped_eval['status']=='unresolved' and capped_eval['verdict']=='unresolved' and capped_eval['positive_surplus'] is None)

        for label,kwargs in (
            ('duplicate support',dict(support=(0,0,1,2,3))),('Boolean support',dict(support=(True,0,2,3,4))),
            ('outside support',dict(support=(0,1,2,3,99))),('negative allowance',dict(allowances=(-1,)*5)),
            ('negative threshold',dict(profile_threshold=-1)),('row mapping',dict(row_outputs=(('missing',('missing',)*4),)*5)),
            ('reversed box',dict(affine_box=((2,1),)+Z[1:]))):
            arguments=dict(dag=dag,row_outputs=rows,targets=Y,allowances=ETA,affine_box=Z,support=SUPPORT);arguments.update(kwargs)
            check('invalid compiler context rejected '+label,rejects(lambda:cofactor.compile_cofactor_program(**arguments)))
        for label,mutate in (
            ('center polynomial',lambda c:c['polynomials'].update(center=(((),F(2)),))),
            ('source claim',lambda c:c.update(source_domain_preserved=False)),
            ('existence',lambda c:c.update(physical_existence_proved=True)),
            ('fallback ledger',lambda c:c.update(source_atom_fallbacks=((0,'fake'),))),
            ('output names',lambda c:c['output_names'].update(positive='foreign'))):
            corrupt=deepcopy(p);mutate(corrupt);corrupt['program_fingerprint']=cofactor._hash({k:v for k,v in corrupt.items() if k!='program_fingerprint'})
            check('self-hashed program corruption rejected '+label,not cofactor.verify_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT,corrupt))
        check('actual target context cannot change',not cofactor.verify_cofactor_program(dag,rows,(0,2,0,0,0),ETA,Z,SUPPORT,p))
        check('actual threshold cannot drift',not cofactor.verify_cofactor_program(dag,rows,Y,ETA,Z,SUPPORT,p,profile_threshold=F(1,100)))
        corrupt=deepcopy(result);corrupt['positive_surplus']=(9,9)
        check('derived surplus corruption rejected',not cofactor.verify_cofactor_evaluation(dag,{'q':(-1,1)},rows,Y,ETA,Z,SUPPORT,corrupt))

    sources=('risley_lattice/cofactor_expression_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/affine_fiber_profile_2026_09_27.py','paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md',
        'paper/COFACTOR_EXPRESSION_2026_09_27.md','experiments/cofactor_expression_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,sept17_positive_surplus_lower='1/4',
        independent_coefficient_LP_lower=str(independent['lower_bound']),formal_symbolic_data_mode=True,
        optical_records_instantiated=0,optical_graphs_constructed=0,optical_states_evaluated=0,optical_forward_calls=0,
        optical_expression_programs_evaluated=0,optical_contractor_visits=0,physical_existence_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources if (ROOT/p).exists()})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_expression_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'generic cofactor checks; correlated surplus1/4, interval LP lower0')


if __name__=='__main__':main()
