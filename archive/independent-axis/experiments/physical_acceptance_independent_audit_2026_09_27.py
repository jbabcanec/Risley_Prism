"""Independent physical-acceptance source audit; no optical numerical calls."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import physical_acceptance_2026_09_27 as physical
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import exact_prior
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)

    # Arbitrary scalar cap probes, never combined into an optical point.
    for capname,index in (('speed_step',0),('wedge',3),('phase_half',6),('beam',14)):
        cap=exact_prior.CAPS[capname]
        for j in range(1,8):
            r=((8-j)*cap.lower+j*cap.upper)/8
            # Independent positive-root rank comparison, not the author's local count.
            below=exact_prior.sturm_root_count(cap.polynomial,F(0),r)
            expected=(below < cap.positive_root_index or exact_prior._evaluate(cap.polynomial,r)==0)
            check('native cap rational probe '+capname+' '+str(j),
                  physical.native_coordinate_membership(index,r)==expected and
                  physical.native_coordinate_membership(index,-r)==expected)
    for index,lo,hi in ((9,exact_prior.ORIGINAL_GLASS_LO,exact_prior.ORIGINAL_GLASS_HI),
                        (12,F(50),F(200)),(13,F(2),F(15)),(16,F(-5),F(5)),(17,F(-5),F(5))):
        check('rational native closed endpoints '+str(index),
              physical.native_coordinate_membership(index,lo) and physical.native_coordinate_membership(index,hi))
        check('rational native exterior '+str(index),
              not physical.native_coordinate_membership(index,lo-F(1,1000)) and
              not physical.native_coordinate_membership(index,hi+F(1,1000)))
    check('binary glass lower endpoint is not silently decimal',
          not physical.native_coordinate_membership(9,F(13,10)))

    for relation,pair,expected in (
        ('eq',(0,0),True),('eq',(-1,1),False),('eq',(0,1),False),
        ('ge',(0,0),True),('ge',(-1,0),False),('gt',(0,1),False),
        ('gt',(1,2),True),('ne',(-1,0),False),('ne',(0,1),False),('ne',(-2,-1),True)):
        result=physical.classify_interval_predicates((('p','v',relation),),{'v':pair})
        check('relation '+relation+' '+str(pair),result['all_predicates_proved']==expected and not result['physical_existence_proved'])
    scope=physical.classify_exit_root_scope(((F(1,10),1),(0,0),(F(1,100),1)))
    check('one zero root blocks strict scope for all exits',scope['all_closed_exit_roots_proved'] and not scope['all_strict_exit_roots_proved'])
    scope=physical.classify_exit_root_scope(((F(1,10),1),(F(1,100),1)))
    check('positive root primitive alone does not assert physics',scope['all_strict_exit_roots_proved'] and not scope['physical_existence_proved'])

    # Free identities of the reconstructed prism, with no assigned ray values.
    Q,V,x,B,E=map(P.variable,range(5));R2=Q*Q+V*V;L=Q*x+V*B
    Nu=Q*L-V*E;Nt=V*L+Q*E;D=Q*B-V*x
    identities={
        'Snell tangential equation after denominator clearing': Q*(Nu-R2*x)-V*(R2*B-Nt),
        'chosen transmitted normal orientation':Q*Nt-V*Nu-R2*E,
        'unit relation modulo original root polynomial':Nu*Nu+Nt*Nt-R2*R2-R2*(L*L+E*E-R2),
        'glass energy decomposition':D*D+L*L-R2*(B*B+x*x),
        'gain identity modulo original root polynomial':Q*(D-E)-R2*B+Nt,
    }
    for label,p in identities.items():check(label,not p.terms)
    U,W,c,s=map(P.variable,range(4));Un=c*U-s*W;Wn=s*U+c*W
    check('rotor squared norm propagates algebraically',not (Un*Un+Wn*Wn-(c*c+s*s)*(U*U+W*W)).terms)
    check('rotor dot and cross equations follow recurrence',not (Un*U+Wn*W-c*(U*U+W*W)).terms and not (Wn*U-Un*W-s*(U*U+W*W)).terms)

    forbidden=AssertionError('No optical numeric acceptance/evaluation permitted')
    with ExitStack() as stack:
        for obj,name in ((physical,'enclose_physical_acceptance'),(physical,'verify_physical_acceptance'),
                         (physical,'evaluate_dag'),(arithmetic,'evaluate_dag'),
                         (extension,'evaluate_dag'),(extension,'enclose_extension_coefficients'),
                         (ReducedTransferGraph,'evaluate'),(ReducedTransferGraph,'witness_from_theta'),(P,'evaluate')):
            stack.enter_context(patch.object(obj,name,side_effect=forbidden))
        graph=build_reduced_transfer_graph(2)
        program=physical.compile_physical_acceptance(graph)
        check('source-only compile succeeds with every numerical path forbidden',program['status']=='ready')
        check('actual source reconstruction verifier passes',physical.verify_physical_acceptance_program(graph,program))
        d=program['declaration'];nodes=program['dag'].nodes
        check('unclipped operations contain no minimum or maximum repair',not any(n.op in ('minimum','maximum') for n in nodes))
        check('all18 source coordinates and all four data rows formal',len(d['physical_input_names'])==18 and len(d['row_bindings'])==4 and len(program['dag'].input_names)==26)
        check('every canonical scalar bound is an obligation',sum(label.startswith('source_bound:') for label,_,_ in d['predicates'])==2*len(graph.variable_names))
        expected_guards={('source_guard:'+c.label,c.relation) for c in graph.inequalities}
        actual_guards={(label,relation) for label,_,relation in d['predicates'] if label.startswith('source_guard:')}
        check('all actual source guard relations retained',actual_guards==expected_guards)
        check('all original exits represented in strict-forward and closed-root gates',
              len(d['branch_bindings'])==12 and
              sum(label.endswith(':original_forward') and relation=='gt' for label,_,relation in d['predicates'])==12 and
              sum(label.endswith(':original_exit_radicand') and relation=='ge' for label,_,relation in d['predicates'])==12)
        check('canonical equalities match actual source identities',set(d['canonical_equations_proved_by_operation_semantics'])=={c.label for c in graph.equalities})
        check('source-only compilation proves neither fit nor existence',program['physical_existence_proved'] is False)

        sparse=physical.compile_physical_acceptance(graph,row_keys=((1,1),),data_radius=50,profile_threshold=F(1,3))
        sd=sparse['declaration']
        check('selected row binds actual original output index',sd['row_bindings'][0]['actual_output_index']==graph.output_indices[1][1])
        check('partial row set never claims full declared record',sd['all_declared_rows_selected'] is False)
        check('data margins apply to original roots at selected row',sum(v['original_data_margin'] is not None for v in sd['branch_bindings'])==3)
        check('data radius and threshold both rebound',
              not physical.verify_physical_acceptance_program(graph,sparse,row_keys=((1,1),),data_radius=49,profile_threshold=F(1,3)) and
              not physical.verify_physical_acceptance_program(graph,sparse,row_keys=((1,1),),data_radius=50,profile_threshold=F(1,4)))
        strict=physical.compile_physical_acceptance(graph,strict_transmission=True)
        check('strict mode changes every exit root relation',all(relation=='gt' for label,_,relation in strict['declaration']['predicates'] if label.endswith(':original_exit_radicand')))
        check('closed program cannot replay as strict',not physical.verify_physical_acceptance_program(graph,program,strict_transmission=True))

        # Diagnostic operation lists are not source authority.
        changed=deepcopy(graph);changed.operations=[]
        rebuilt=physical.compile_physical_acceptance(changed)
        check('corrupt diagnostic operation list is ignored in favor of canonical reconstruction',
              rebuilt['status']=='ready' and rebuilt['dag']==program['dag'])
        # Extra restrictions and exact witness variables remain explicit.
        extra=deepcopy(graph);a=extra._variable('audit_aux');extra._bound(a,-2,2)
        extra.equalities.append(Constraint('audit:identity',a-P.variable(3),'eq'))
        extra.inequalities.extend((Constraint('audit:nonzero',a,'ne'),Constraint('audit:strict',a+2,'gt')))
        extra.rational_bounds[12]=(F(51),F(199))
        ep=physical.compile_physical_acceptance(extra);ed=ep['declaration']
        check('extra coordinate has an explicit rational witness input',len(ed['auxiliary_bindings'])==1 and ed['auxiliary_bindings'][0][1]=='audit_aux')
        check('added equality demands exact zero',('source_equality:audit:identity','accept:source_equality:audit:identity','eq') in ed['predicates'])
        check('strict and nonzero added guards preserve their relations',
              ('source_guard:audit:nonzero','accept:source_guard:audit:nonzero','ne') in ed['predicates'] and
              ('source_guard:audit:strict','accept:source_guard:audit:strict','gt') in ed['predicates'])
        check('source affine narrowing remains a mandatory bound',ed['source_cell'][12]==(F(51),F(199)))
        check('old program cannot ignore a new source restriction',not physical.verify_physical_acceptance_program(extra,program))

        for kind in ('changed_equal_polynomial','missing_guard','changed_guard_sign','bound_broadened','wrong_output','wrong_dt','duplicate_label'):
            altered=deepcopy(graph)
            if kind=='changed_equal_polynomial':
                c=altered.equalities[0];altered.equalities[0]=Constraint(c.label,c.polynomial+1,c.relation)
            elif kind=='missing_guard':altered.inequalities.pop()
            elif kind=='changed_guard_sign':
                c=altered.inequalities[0];altered.inequalities[0]=Constraint(c.label,-c.polynomial,c.relation)
            elif kind=='bound_broadened':altered.rational_bounds[12]=(F(49),F(200))
            elif kind=='wrong_output':altered.output_indices[0][0]=altered.output_indices[0][1]
            elif kind=='wrong_dt':altered.dt=F(1,10)
            else:altered.equalities.append(altered.equalities[0])
            check('reject actual source corruption '+kind,physical.compile_physical_acceptance(altered)['status']=='unresolved')
        for field,value in (('physical_existence_proved',True),('strict_transmission',True),('all_declared_rows_selected',False)):
            forged=deepcopy(program)
            if field=='physical_existence_proved':forged[field]=value
            else:forged['declaration'][field]=value
            check('reject forged acceptance scope '+field,not physical.verify_physical_acceptance_program(graph,forged))
        check('resource refusal is unresolved without DAG',physical.compile_physical_acceptance(graph,max_nodes=0)['dag'] is None)

    # Read-only review of the unexecuted numerical flag construction.
    source=inspect.getsource(physical.enclose_physical_acceptance)
    check('numerical implementation explicitly gates strict witness on every original exit root',
          "strict_witness = accepted and root_scope['all_strict_exit_roots_proved']" in source)
    check('physical existence and full200 flags use strict witness',
          'physical_existence_proved=strict_witness' in source and
          "full200_record_fit_proved=strict_witness and d['all_declared_rows_selected'] and d['sample_count'] == 200" in source)
    check('candidate fit is evaluated at reconstructed physical outputs',
          "Y = values[graph.output_indices[k][axis]]" in inspect.getsource(physical.compile_physical_acceptance))
    check('same threshold participates in data cap',
          'max(abs(v)+e+threshold for v, e in zip(y, eta))' in source)
    paths=('risley_lattice/physical_acceptance_2026_09_27.py','paper/PHYSICAL_ACCEPTANCE_2026_09_27.md',
           'risley_lattice/exact_prior.py','risley_lattice/reduced_transfer_graph.py',
           'risley_lattice/center_extension_compiler_2026_09_27.py',
           'risley_lattice/center_expression_arithmetic_2026_09_27.py',
           'paper/PHYSICAL_ACCEPTANCE_INDEPENDENT_AUDIT_2026_09_27.md',
           'experiments/physical_acceptance_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        optical_numerical_calls=0,optical_records=0,optical_states=0,
        numerical_acceptance_path_executed=False,physical_fit_demonstrated=False,
        scope='Independent source, scalar native membership, generic predicates, and free polynomial identities only.')
    out=ROOT/'experiments/results/universal_attack_2026_09_27/physical_acceptance_independent_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks),'optical_numerical_calls':0}))


if __name__=='__main__':main()
