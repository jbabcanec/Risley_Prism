"""Independent symbolic-source audit plus unrelated exact generic DAG checks."""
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
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as reference
from risley_lattice import center_extension_compiler_2026_09_27 as carrier
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial as P,Constraint,BoundValue


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refused(name,call):
        try:call()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    # Free symbolic transfer coefficients, not physical values.
    K,H,J,b,x,B,z,d,g,p=S.symbols('K H J beam x B z d g p',nonzero=True)
    beta=6*b*K+3*H+3*x/B
    assembled=beta+d*x/z+g*J+p*K
    previous=K*(p+6*b)+3*H+g*J
    flat=previous+3*x/B+d*x/z
    check('independent shared affine reconstruction',S.cancel(assembled-flat)==0)
    check('terminal flat gain rational cancellation uses positive denominators',S.cancel(B*z/(z*B)-1)==0)
    check('distance column is original outgoing slope',S.diff(flat,d)==x/z)
    check('gap and source columns retain upstream products',S.diff(flat,g)==J and S.diff(flat,p)==K)
    check('terminal glass survives in the offset',S.diff(beta,B)==-3*x/B**2)
    check('flat air root exceeds all raw vertical lower clamps',all(t*t<F(1,2) for t in carrier.TAU))
    check('flat glass denominator exceeds universal clamp',F(119,100)>F(83,100)**2)
    check('flat offset and slope fit declared terminal caps',F(50,119)<carrier.GLASS_OFFSET_CAP[2]**2 and 1<carrier.SLOPE_CAP[2])
    check('flat gain fits universal transfer cap',F(0)<1<carrier.GAIN)

    # Generic arithmetic only; no actual source is passed to an evaluator.
    builder=arithmetic.ExpressionBuilder()
    erase=builder.input('erase');u=builder.input('u');v=builder.input('v')
    opaque=builder.minimum(u,v)+builder.maximum(u,v)
    f=erase*(u-v).square()+(1+v.square()).sqrt()+opaque
    source=builder.freeze({'f':f})
    translated=reference.substitute_reference_input(source,'erase',0)
    ancestors=reference.input_ancestors(translated['dag'],('f',))['f']
    check('erased multiplier absent but live opaque inputs retained',ancestors==('u','v'))
    check('whole source prefix survives dependency removal',translated['dag'].nodes[:len(source.nodes)]==source.nodes)
    check('every source node translated exactly once',len(translated['translated_node_indices'])==len(source.nodes))
    generic_count=0
    for ee,uu,vv,expected in ((2,F(-3,4),F(3,4),F(5,4)),(-5,F(7,4),F(-3,4),F(9,4)),(7,F(1),F(0),F(2))):
        ev=arithmetic.evaluate_dag(translated['dag'],{'erase':ee,'u':uu,'v':vv},include_trace=False)
        assert ev['status']=='ready' and ev['output_intervals']['f']==(expected,expected)
        generic_count+=1
    check('generic nonzero candidates use independent zero reference',generic_count==3)
    # The original invalid domain must remain even if the reference is valid.
    bad_builder=arithmetic.ExpressionBuilder();q=bad_builder.input('q')
    original_bad=bad_builder.freeze({'f':q.sqrt()+1})
    repaired=reference.substitute_reference_input(original_bad,'q',4)
    check('valid reference cannot erase invalid original domain',arithmetic.evaluate_dag(repaired['dag'],{'q':-1},include_trace=False)['status']=='unresolved')
    # Conversely, an original valid point cannot hide an invalid reference.
    for name in ('sqrt','reciprocal'):
        bb=arithmetic.ExpressionBuilder();q=bb.input('q')
        hidden=(q-1).sqrt() if name=='sqrt' else q.reciprocal()
        original=bb.freeze({'f':hidden*0+2})
        ref=reference.substitute_reference_input(original,'q',0)
        check('translated canceled domain retained '+name,arithmetic.evaluate_dag(ref['dag'],{'q':2},include_trace=False)['status']=='unresolved')
    sign_builder=arithmetic.ExpressionBuilder();e=sign_builder.input('e');u=sign_builder.input('u')
    sign_source=sign_builder.freeze({'f':u.square().sqrt()+e})
    sign_ref=reference.substitute_reference_input(sign_source,'e',0)
    check('nonconstant square root retains absolute-value sign',arithmetic.evaluate_dag(sign_ref['dag'],{'e':5,'u':-3},include_trace=False)['output_intervals']['f']==(F(3),F(3)))
    refused('generic bool reference literal rejected',lambda:reference.substitute_reference_input(source,'erase',False))
    refused('generic float reference literal rejected',lambda:reference.substitute_reference_input(source,'erase',0.0))
    refused('generic insufficient node cap rejected',lambda:reference.substitute_reference_input(source,'erase',0,max_nodes=1))

    forbidden=AssertionError('Numerical actual-source operation forbidden by independent audit')
    blocked=((carrier,'enclose_extension_coefficients'),(carrier,'evaluate_dag'),(carrier,'verify_evaluation'),
             (arithmetic,'evaluate_dag'),(arithmetic,'verify_evaluation'),(ReducedTransferGraph,'evaluate'),
             (ReducedTransferGraph,'witness_from_theta'),(ReducedTransferGraph,'observation_constraints'),(P,'evaluate'))
    with ExitStack() as stack:
        for owner,name in blocked:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        graph=build_reduced_transfer_graph(7);before=reference._fingerprint(graph)
        rows=((6,1),(0,0),(3,1))
        compiled=reference.compile_flat_terminal_reference(graph,row_keys=rows)
        check('distinct seven-sample sparse actual source compiles symbolically',compiled['status']=='ready')
        check('compilation leaves actual source unchanged',reference._fingerprint(graph)==before)
        check('fresh actual caller replay accepts sparse map',reference.verify_flat_terminal_reference(graph,compiled,row_keys=rows))
        decl=compiled['declaration'];dag=compiled['dag']
        check('all eighteen candidate inputs remain',len(dag.input_names)==18 and dag.input_names==reference.INPUT_NAMES)
        check('exact source grid retained',decl['sample_step']==F(1,20) and decl['sample_count']==7)
        check('caller row order and physical output indices retained',tuple(item['row_key'] for item in decl['row_bindings'])==rows and all(item['actual_output_index']==graph.output_indices[item['sample']][item['axis']] for item in decl['row_bindings']))
        check('all original candidate operation nodes retained',dag.nodes[:len(compiled['carrier']['dag'].nodes)]==compiled['carrier']['dag'].nodes)
        selected=tuple(item['reference_output'] for item in decl['row_bindings'])
        deps=reference.input_ancestors(dag,selected)
        check('terminal rotor disappears from every selected output ancestry',all(not set(names)&set(reference.TERMINAL_ROTOR_NAMES) for names in deps.values()))
        check('terminal glass and correct source remain independently',all('n3' in deps[item['reference_output']] and ('source_x' if item['axis']==0 else 'source_y') in deps[item['reference_output']] and ('source_y' if item['axis']==0 else 'source_x') not in deps[item['reference_output']] for item in decl['row_bindings']))
        check('all three binary glass intervals retained',all(decl['candidate_input_bounds'][name]==(F(1.3),F(1.8)) for name in ('n1','n2','n3')))
        check('global extension rather than margin-clamped data variant',compiled['carrier']['declaration']['data_radius'] is None)
        check('native angle and qualifying premise remain separate',decl['original_fifteen_degree_membership_verified'] is False and decl['qualifying_output_or_half_margin_premise_verified'] is False)
        check('external reference is not a candidate witness',decl['flattened_reference_is_not_a_candidate_witness'] and not decl['reference_membership_in_candidate_cell_required'])
        check('no observations introduced into source program',set(dag.input_names)==set(reference.INPUT_NAMES))
        narrow=deepcopy(graph)
        narrow.rational_bounds[5]=(F(-1,5),F(-1,10))
        narrow.rational_bounds[3]=(F(1,10),F(1,5))
        narrow.rational_bounds[12]=(F(60),F(80))
        narrow.rational_bounds[16]=(F(-2),F(-1))
        narrow.equalities.append(Constraint('audit_candidate_coupling',P.variable(3)+P.variable(5),'eq'))
        narrow_before=reference._fingerprint(narrow)
        external=reference.compile_flat_terminal_reference(narrow,row_keys=rows)
        check('negative nonzero terminal source cell retains external zero reference',external['status']=='ready')
        bounds=external['declaration']['candidate_input_bounds']
        check('candidate wedge and geometry not broadened by reference',bounds['a3']==(F(-1,5),F(-1,10)) and bounds['d_W']==(60,80) and bounds['source_x']==(-2,-1))
        check('extra coupling remains a candidate obligation',external['declaration']['source_extra_constraints_remain_candidate_obligations'] and external['declaration']['source_fingerprint']==narrow_before and reference._fingerprint(narrow)==narrow_before)
        check('external comparison replays against actual restricted source',reference.verify_flat_terminal_reference(narrow,external,row_keys=rows))
        check('native affine box distinguished from local affine box',external['declaration']['full_native_affine_box']==carrier.NATIVE_AFFINE_BOX and external['declaration']['source_affine_bounds']!=carrier.NATIVE_AFFINE_BOX)
        check('complete candidate containment helper keeps intervals',reference.candidate_input_box(external,dict(bounds))==bounds)
        refused('zero reference is not accepted as candidate a3 interval',lambda:reference.candidate_input_box(external,{**bounds,'a3':(0,0)}))
        refused('candidate missing source coordinate rejected',lambda:reference.candidate_input_box(external,{name:pair for name,pair in bounds.items() if name!='source_y'}))
        check('restricted source cannot impersonate original source',not reference.verify_flat_terminal_reference(graph,external,row_keys=rows))
        for badrows in (tuple(reversed(rows)),None,((6,0),(0,0),(3,1))):
            check('caller row ownership rebound '+str(badrows),not reference.verify_flat_terminal_reference(graph,compiled,row_keys=badrows))
        for field,value in (('reference_substitution',('a3',F(1,10))),('reference_membership_in_candidate_cell_required',True),('physical_existence_proved',True)):
            corrupt=deepcopy(compiled);corrupt['declaration'][field]=value
            check('changed reference semantic declaration rejected '+field,not reference.verify_flat_terminal_reference(graph,corrupt,row_keys=rows))
        corrupt=deepcopy(compiled);corrupt['declaration']['terminal_glass_retained']=1
        check('equal bool-int metadata alias rejected',corrupt==compiled and not reference.verify_flat_terminal_reference(graph,corrupt,row_keys=rows))
        corrupt=deepcopy(compiled);corrupt['declaration']['row_bindings'][0]['axis']=True
        check('equal bool-int row-axis alias rejected',corrupt==compiled and not reference.verify_flat_terminal_reference(graph,corrupt,row_keys=rows))
        corrupt=deepcopy(compiled);corrupt['declaration']['reference_input_dependencies'][selected[0]]=()
        check('invented dependency elimination rejected',not reference.verify_flat_terminal_reference(graph,corrupt,row_keys=rows))
        corrupted_outputs=tuple((name,dict(dag.outputs)[selected[1]]) if name==selected[0] else (name,index) for name,index in dag.outputs)
        corrupt=dict(compiled,dag=arithmetic.ExpressionDAG(dag.nodes,dag.input_names,corrupted_outputs))
        check('source output expression substitution rejected',not reference.verify_flat_terminal_reference(graph,corrupt,row_keys=rows))
        for j in (9,10,11):
            altered=deepcopy(graph);altered.priors[j]=replace(altered.priors[j],upper=BoundValue('rational',F(9,5)))
            failed=reference.compile_flat_terminal_reference(altered,row_keys=rows)
            check('native binary glass prior change rejected index '+str(j),failed['status']=='unresolved' and failed['dag'] is None)
        altered=deepcopy(graph);altered.dt=F(1,21)
        check('modified exact source clock rejected',reference.compile_flat_terminal_reference(altered,row_keys=rows)['status']=='unresolved')
        altered=deepcopy(graph);altered.equalities[0]=replace(altered.equalities[0],polynomial=altered.equalities[0].polynomial+1)
        check('modified canonical source equation rejected',reference.compile_flat_terminal_reference(altered,row_keys=rows)['status']=='unresolved')
        altered=deepcopy(graph);altered.inequalities=altered.inequalities[:-1]
        check('missing canonical guard rejected',reference.compile_flat_terminal_reference(altered,row_keys=rows)['status']=='unresolved')
        check('boolean sparse row index rejected',reference.compile_flat_terminal_reference(graph,row_keys=((False,0),))['status']=='unresolved')
        capped=reference.compile_flat_terminal_reference(graph,row_keys=rows,max_nodes=2)
        check('resource limit returns no usable partial DAG',capped['status']=='unresolved' and capped['dag'] is None)
        changed=deepcopy(graph);original_substitution=reference.substitute_reference_input
        def mutate_during_substitution(*args,**kwargs):
            result=original_substitution(*args,**kwargs)
            changed.rational_bounds[12]=(F(60),F(200))
            return result
        with patch.object(reference,'substitute_reference_input',side_effect=mutate_during_substitution):
            result=reference.compile_flat_terminal_reference(changed,row_keys=rows)
        check('in-flight actual source mutation caught transactionally',result['status']=='unresolved' and result['dag'] is None and 'changed' in result['reason'].lower())
        check('source association not promoted to exclusion or reconstruction',all(decl[name] is False for name in ('physical_existence_proved','actual_optical_exclusion_proved','useful_whole_cell_confinement_proved','full18_recovery_proved')))
    paths=('paper/FLAT_TERMINAL_REFERENCE_SOURCE_INDEPENDENT_AUDIT_V18_2026_09_27.md',
        'experiments/flat_terminal_reference_source_independent_audit_v18_2026_09_27.py',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py','paper/FLAT_TERMINAL_REFERENCE_SOURCE_V18_2026_09_27.md',
        'experiments/flat_terminal_reference_source_v18_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/flat_terminal_reference_source_v18.json',
        'risley_lattice/center_extension_compiler_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/output_transmission_margins_2026_09_27.py','risley_lattice/reduced_transfer_graph.py',
        'paper/CENTER_EXTENSION_COMPILER_2026_09_27.md','paper/TERMINAL_HARMONIC_CUT_V17_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_exact_probe_count=generic_count,
        symbolic_actual_source_sample_count=7,symbolic_actual_selected_rows=3,symbolic_actual_node_count=compiled['node_count'],
        actual_source_and_row_association_verified=True,reference_membership_in_candidate_cell_required=False,
        original_fifteen_degree_membership_verified=False,qualifying_output_premise_verified=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/flat_terminal_reference_source_independent_audit_v18.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),symbolic_nodes=compiled['node_count'])))


if __name__=='__main__':main()
