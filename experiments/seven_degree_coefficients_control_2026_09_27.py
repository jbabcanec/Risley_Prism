"""Symbolic source reconstruction only; no optical data or DAG evaluation."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial,Constraint,Prior,BoundValue
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as clipped
from risley_lattice import seven_degree_coefficients_2026_09_27 as compiler
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork


def main():
    checks=[]
    def check(label,value):
        if not value:raise AssertionError(label)
        checks.append(label)
    forbidden=AssertionError('No optical values, records, centers or contraction authorized')
    with ExitStack() as stack:
        for owner,names in ((ReducedTransferGraph,('evaluate','witness_from_theta','observation_constraints')),
            (Polynomial,('evaluate','absolute_sum')),
            (arithmetic,('evaluate_dag','verify_evaluation')),
            (clipped,('evaluate_dag','verify_evaluation','enclose_extension_coefficients','verify_extension_enclosure')),
            (PolynomialContractorNetwork,('contract',))):
            for name in names:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        graph=build_reduced_transfer_graph(2)
        before=compiler._fingerprint(graph)
        result=compiler.compile_seven_degree_coefficients(graph)
        check('actual canonical two-sample source compiles symbolically',result['status']=='ready')
        check('actual complete program freshly reconstructs',compiler.verify_seven_degree_coefficients(graph,result))
        dag=result['dag'];d=result['declaration']
        check('exactly fourteen physical nonlinear inputs and no affine placeholders',dag.input_names==compiler.INPUT_NAMES and len(dag.input_names)==14)
        check('all four native affine intervals remain free',d['affine_bounds']==compiler.NATIVE_AFFINE_BOX and d['affine_indices']==(12,13,16,17))
        check('source domain explicitly intersects rational seven-degree caps',d['input_bounds']==compiler.DOMAIN_CAPS and d['source_nonlinear_bounds']!=d['input_bounds'] and d['domain_is_source_intersection'])
        check('native binary64 glass and exact grid retained',d['input_bounds'][9]==(F(1.3),F(1.8)) and d['rational_sample_step']==F(1,20))
        check('no clipping or artificial denominator floor operation occurs',all(node.op not in ('minimum','maximum') for node in dag.nodes))
        check('all actual source output row associations retained',all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        index={name:j for j,name in enumerate(graph.variable_names)}
        for row in d['row_bindings']:
            k,axis=row['sample'],row['axis'];prefix=f'output_{axis}_{k}'
            coefficients=tuple(Polynomial(dict(terms)) for terms in row['canonical_coefficient_polynomials'])
            beta=6*Polynomial.variable(14+axis)*Polynomial.variable(index[prefix+'_K'])+3*Polynomial.variable(index[prefix+'_H'])
            expected=(beta,Polynomial.variable(index[f'prism_{axis}_{k}_2_T']),
                Polynomial.variable(index[prefix+'_J']),
                Polynomial.variable(index[prefix+'_K']) if axis==0 else Polynomial.constant(0),
                Polynomial.variable(index[prefix+'_K']) if axis==1 else Polynomial.constant(0))
            check(f'row{k}:{axis} exact affine extraction agrees with independent transfer formula',all(a.terms==b.terms for a,b in zip(coefficients,expected)))
        actual_guards={j for j,node in enumerate(dag.nodes) if node.op in ('sqrt','reciprocal')}
        check('every domain operation has an actual argument-node proof binding',
              {g['operation_node'] for g in d['guard_bindings']}==actual_guards and
              all(dag.nodes[g['operation_node']].args==(g['argument_node'],) and g['lower']>0 for g in d['guard_bindings']))
        check('every source exit has its own raw strict domain binding',len(d['exit_bindings'])==12 and all(e['unscaled_radicand_lower']==F(759,16384) and e['forward_lower']==F(1,20) for e in d['exit_bindings']))
        check('retained canonical prefix contains every nonaffine nonoutput variable',
            {j for j,node in d['canonical_variable_bindings']}==set(range(len(graph.variable_names)))-set(compiler.AFFINE)-{j for row in graph.output_indices for j in row})
        check('all unsafe existence and broad-coverage conclusions remain false',not d['physical_existence_proved'] and not d['native_angular_membership_proved'] and not d['full_prior_coverage_proved'] and not d['natural_interval_success_proved'] and not d['inverse_recovery_proved'])
        check('numerical source operations are explicitly untrusted',not d['source_diagnostic_operations_trusted'] and d['canonical_operations_reconstructed'])
        changed=deepcopy(graph);changed.operations=[]
        check('mutable diagnostic operation deletion cannot change compiled source',compiler.compile_seven_degree_coefficients(changed)==result)
        sparse=compiler.compile_seven_degree_coefficients(graph,row_keys=((1,1),(0,0)))
        check('sparse reordered rows bind caller selection exactly',sparse['declaration']['row_keys']==((1,1),(0,0)) and not compiler.verify_seven_degree_coefficients(graph,sparse) and compiler.verify_seven_degree_coefficients(graph,sparse,row_keys=((1,1),(0,0))))
        narrow=deepcopy(graph);narrow.rational_bounds[3]=(F(0),F(1,16));narrow.rational_bounds[12]=(F(100),F(110))
        narrowed=compiler.compile_seven_degree_coefficients(narrow)
        check('narrow source box retained while full affine outer fiber remains',narrowed['declaration']['input_bounds'][3]==(0,F(1,16)) and narrowed['declaration']['source_affine_bounds'][0]==(100,110) and narrowed['declaration']['affine_bounds']==compiler.NATIVE_AFFINE_BOX)
        check('narrow-source compilation cannot attach to original source',not compiler.verify_seven_degree_coefficients(graph,narrowed))
        empty=deepcopy(graph);empty.rational_bounds[3]=(F(1,4),F(1,3))
        rejected=compiler.compile_seven_degree_coefficients(empty)
        check('empty restricted intersection provides no usable DAG',rejected['status']=='unresolved' and rejected['reason']=='empty_seven_degree_intersection' and rejected['dag'] is None)
        extra=deepcopy(graph);extra.inequalities.append(Constraint('audit:source_restriction',Polynomial.variable(16),'ge'))
        extended=compiler.compile_seven_degree_coefficients(extra)
        check('extra source restriction changes binding but not coefficient formula',extended['status']=='ready' and extended['dag']==dag and extended['declaration']['source_extra_constraints_not_certified_by_formula_upper'] and not compiler.verify_seven_degree_coefficients(extra,result))
        for label,mutate in (('required equality',lambda g:g.equalities.pop()),
            ('required guard',lambda g:g.inequalities.pop()),('actual output order',lambda g:g.output_indices[1].reverse()),
            ('native glass prior',lambda g:g.priors.__setitem__(9,Prior(9,BoundValue('rational',F(13,10)),BoundValue('rational',F(9,5))))),
            ('broadened original coordinate',lambda g:g.rational_bounds.__setitem__(3,(-F(1,2),F(1,2))))):
            bad=deepcopy(graph);mutate(bad)
            check('source corruption rejected: '+label,compiler.compile_seven_degree_coefficients(bad)['status']=='unresolved')
        for label,kwargs in (('zero node cap',dict(max_nodes=0)),('tiny node cap',dict(max_nodes=30)),
            ('negative node cap',dict(max_nodes=-1)),('duplicate rows',dict(row_keys=((0,0),(0,0))))):
            bad=compiler.compile_seven_degree_coefficients(graph,**kwargs)
            check('resource/selection refusal keeps no DAG: '+label,bad['status']=='unresolved' and bad['dag'] is None)
        for field,value in (('physical_existence_proved',True),('all_guard_arguments_analytically_positive',False),
            ('input_bounds',d['source_nonlinear_bounds']),('row_outputs',())):
            bad=deepcopy(result);bad['declaration'][field]=value;bad['fingerprint']=compiler._digest(bad['declaration'])
            check('self-hashed semantic declaration forgery rejected: '+field,not compiler.verify_seven_degree_coefficients(graph,bad))
        bad=deepcopy(result);bad['declaration']['guard_bindings'][0]['lower']=F(999);bad['fingerprint']=compiler._digest(bad['declaration'])
        check('self-hashed domain-floor forgery rejected',not compiler.verify_seven_degree_coefficients(graph,bad))
        bad=deepcopy(result);bad['physical_existence_proved']=0
        check('integer zero cannot replace a semantic false claim',not compiler.verify_seven_degree_coefficients(graph,bad))
        bad=deepcopy(result);bad['declaration']['canonical_operations_reconstructed']=1
        check('integer one cannot replace a semantic true claim',not compiler.verify_seven_degree_coefficients(graph,bad))
        changed=deepcopy(graph)
        original_freeze=compiler._CappedBuilder.freeze
        def mutate_on_freeze(builder,outputs):
            frozen=original_freeze(builder,outputs)
            changed.inequalities.append(Constraint('audit:inflight',Polynomial.variable(17),'ge'))
            return frozen
        with patch.object(compiler._CappedBuilder,'freeze',mutate_on_freeze):
            interrupted=compiler.compile_seven_degree_coefficients(changed)
        check('inflight actual source mutation rejects compilation',interrupted['status']=='unresolved' and interrupted['dag'] is None)
        check('source graph is not changed by successful compilation',compiler._fingerprint(graph)==before)
        full=compiler.compile_seven_degree_coefficients(build_reduced_transfer_graph(200))
        check('full200 actual source compiles all400 coefficient rows',full['status']=='ready' and len(full['declaration']['row_bindings'])==400)
        check('full200 retains14inputs and1200original exit branches',len(full['dag'].input_names)==14 and len(full['declaration']['exit_bindings'])==1200)
    paths=('risley_lattice/seven_degree_coefficients_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py','risley_lattice/output_transmission_margins_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/SEVEN_DEGREE_COEFFICIENTS_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_coefficients_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        full200_source_nodes=full['node_count'],full200_coefficient_rows=400,
        full200_guard_bindings=len(full['declaration']['guard_bindings']),
        full200_domain_operation_nodes=len({g['operation_node'] for g in full['declaration']['guard_bindings']}),
        full200_exit_branches=1200,nonlinear_inputs=14,affine_unknowns=4,
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
        optical_forward_calls=0,optical_contractor_visits=0,physical_existence_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_coefficients_control.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'source-only controls; full200 nodes',full['node_count'])


if __name__=='__main__':main()
