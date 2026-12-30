"""Symbolic optical source checks and separate generic substitution controls."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as carrier
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial as P,Constraint,BoundValue


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)

    # Free identities; no optical parameter vector is substituted or evaluated.
    x,z,B,K2,H2,J2,beam,p,d,g,n3=sp.symbols('x z B K2 H2 J2 beam p d g n3',nonzero=True)
    Mflat=B*z/(z*B)
    reference=K2*(p+6*beam)+3*H2+g*J2+3*x/B+d*x/z
    canonical=Mflat*K2*(p+6*beam)+3*(Mflat*H2+Mflat*x/B)+g*Mflat*J2+d*x/z
    check('free last flat transfer gain exactly one',sp.cancel(Mflat-1)==0)
    check('free canonical reference output identity',sp.cancel(canonical-reference)==0)
    check('reference retains four affine coefficients',tuple(sp.diff(reference,v) for v in (d,g,p))==(x/z,J2,K2))
    check('terminal glass only changes flat glass offset',sp.simplify(sp.diff(reference.subs(B,sp.sqrt(n3*n3-x*x)),n3)+3*x*n3/(n3*n3-x*x)**sp.Rational(3,2))==0)
    check('half margin exceeds terminal denominator clamp',F(1,2)>carrier.TAU[2]**2)
    check('half margin flat glass denominator exceeds guard',F(169,100)-F(1,2)>F(83,100)**2)
    check('native binary glass lies inside proven rational upper cap',F(1.8)<F(1801,1000)<F(19,10))
    check('flat unit gain lies inside original gain clamp',0<1<carrier.GAIN)
    check('flat shift lies inside original third shift clamp',F(50,119)<carrier.GLASS_OFFSET_CAP[2]**2)
    check('half margin flat air slope lies inside original cap',1<carrier.SLOPE_CAP[2]**2)

    # An unrelated generic DAG tests substitution and source-domain retention.
    b=arithmetic.ExpressionBuilder()
    a=b.input('erase');h=b.input('hidden');phase=b.input('phase');v=b.input('v')
    dist=b.input('dist');gap=b.input('gap');sx=b.input('sx');sy=b.input('sy')
    expression=a*(h.square()+phase.square())+(1+v.square()).sqrt()+dist*v+gap*(v-1)+sx*(1+v)+sy*v.square()
    abstract=b.freeze({'f':expression})
    transformed=k.substitute_reference_input(abstract,'erase',0)
    dependencies=k.input_ancestors(transformed['dag'],('f',))['f']
    check('generic exact-zero substitution erases hidden coefficient ancestors',not set(dependencies)&{'erase','hidden','phase'})
    check('generic substitution preserves every original prefix node',transformed['dag'].nodes[:len(abstract.nodes)]==abstract.nodes)
    check('generic translation covers every original node',len(transformed['translated_node_indices'])==len(abstract.nodes))
    generic_probes=0
    for erased,hidden,phase_value in product((F(1),F(3,2)),(F(-2),F(0),F(2)),(F(-3,4),F(0),F(3,4))):
        supplied=dict(erase=erased,hidden=hidden,phase=phase_value,v=F(3,4),dist=F(2),gap=F(3),sx=F(4),sy=F(5))
        result=arithmetic.evaluate_dag(transformed['dag'],supplied,bits=128,include_trace=False)
        expected=F(5,4)+2*F(3,4)+3*(F(3,4)-1)+4*(1+F(3,4))+5*F(3,4)**2
        assert result['status']=='ready' and result['output_intervals']['f']==(expected,expected)
        generic_probes+=1
    check('generic internal reference outside supplied candidate point is exact',generic_probes==18)
    for op in ('sqrt','reciprocal'):
        bb=arithmetic.ExpressionBuilder();q=bb.input('q')
        invalid=(q-2).sqrt() if op=='sqrt' else q.reciprocal()
        source=bb.freeze({'f':0*invalid+3})
        transformed_bad=k.substitute_reference_input(source,'q',0)
        result=arithmetic.evaluate_dag(transformed_bad['dag'],{'q':3},include_trace=False)
        check('canceled translated '+op+' domain remains unresolved',result['status']=='unresolved')
    # No identity sqrt(v²)=v or reciprocal cancellation is performed.
    bb=arithmetic.ExpressionBuilder();aa=bb.input('a');vv=bb.input('v')
    nonlinear=bb.freeze({'f':vv.square().sqrt()+vv*vv.reciprocal()+aa})
    translated=k.substitute_reference_input(nonlinear,'a',0)
    check('generic root sign is not guessed',arithmetic.evaluate_dag(translated['dag'],{'a':1,'v':-2},include_trace=False)['output_intervals']['f']==(F(3),F(3)))
    check('generic reciprocal cancellation cannot erase zero domain',arithmetic.evaluate_dag(translated['dag'],{'a':1,'v':0},include_trace=False)['status']=='unresolved')
    reject('generic symbolic node budget is transactional',lambda:k.substitute_reference_input(abstract,'erase',0,max_nodes=0))
    reject('generic nonexact substitution literal refused',lambda:k.substitute_reference_input(abstract,'erase',0.0))

    forbidden=AssertionError('Numerical optical/rotor/observation operation forbidden')
    with patch.object(carrier,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(carrier,'evaluate_dag',side_effect=forbidden), \
         patch.object(carrier,'verify_evaluation',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2);original=k._fingerprint(graph)
        compiled=k.compile_flat_terminal_reference(graph)
        check('actual source compilation with every evaluator forbidden',compiled['status']=='ready')
        check('actual source remains unchanged',k._fingerprint(graph)==original)
        check('fresh actual source reconstruction accepts',k.verify_flat_terminal_reference(graph,compiled))
        decl=compiled['declaration'];dag=compiled['dag']
        check('all18 named source inputs retained',dag.input_names==k.INPUT_NAMES and len(dag.input_names)==18)
        check('physical and candidate bound maps are identical',decl['physical_input_bounds']==decl['candidate_input_bounds'] and set(decl['physical_input_bounds'])==set(k.INPUT_NAMES))
        check('actual affine bounds retained in correct source order',tuple(decl['physical_input_bounds'][n] for n in k.AFFINE_NAMES)==carrier.NATIVE_AFFINE_BOX)
        check('native stored binary glass bounds retained',all(decl['physical_input_bounds'][name]==(F(1.3),F(1.8)) for name in ('n1','n2','n3')))
        check('no observation names introduced',set(dag.input_names)==set(k.INPUT_NAMES))
        check('original exact sample clock and row keys retained',decl['sample_step']==F(1,20) and decl['sample_count']==2 and decl['row_keys']==((0,0),(0,1),(1,0),(1,1)))
        check('actual output mapping retained',all(b['actual_output_index']==graph.output_indices[b['sample']][b['axis']] for b in decl['row_bindings']))
        selected=tuple(b['reference_output'] for b in decl['row_bindings'])
        dep=k.input_ancestors(dag,selected)
        check('every actual reference excludes terminal rotor coordinates',all(not set(names)&set(k.TERMINAL_ROTOR_NAMES) for names in dep.values()))
        check('terminal glass remains in every reference',all('n3' in names for names in dep.values()))
        check('correct same-axis source position retained',all(('source_x' if b['axis']==0 else 'source_y') in dep[b['reference_output']] for b in decl['row_bindings']))
        check('opposite-axis source position absent',all(('source_y' if b['axis']==0 else 'source_x') not in dep[b['reference_output']] for b in decl['row_bindings']))
        check('candidate source prefix exactly preserved',dag.nodes[:len(compiled['carrier']['dag'].nodes)]==compiled['carrier']['dag'].nodes)
        check('all original reference nodes have a symbolic translation',len(compiled['substitution']['translated_node_indices'])==len(compiled['carrier']['dag'].nodes))
        check('universal mode rather than data-margin mode',compiled['carrier']['declaration']['data_radius'] is None)
        check('physical and qualifying premises remain unproved',not any(decl[n] for n in ('original_fifteen_degree_membership_verified','qualifying_output_or_half_margin_premise_verified','physical_existence_proved','actual_optical_exclusion_proved','useful_whole_cell_confinement_proved','full18_recovery_proved')))
        check('comparison is not a candidate-feasibility claim',decl['flattened_reference_is_not_a_candidate_witness'] and not decl['reference_membership_in_candidate_cell_required'])
        # Source cells with a3!=0 still admit the reference comparison. This is
        # a symbolic bound restriction, not a supplied optical parameter point.
        narrow=deepcopy(graph);narrow.rational_bounds[5]=(F(1,10),F(1,5))
        narrow.rational_bounds[12]=(F(70),F(90));narrow.rational_bounds[16]=(F(1),F(2))
        narrow.inequalities.append(Constraint('extra_candidate_a3_positive',P.variable(5)-F(1,10),'ge'))
        tightened=k.compile_flat_terminal_reference(narrow)
        check('nonzero candidate terminal cell does not reject flat reference',tightened['status']=='ready')
        check('candidate wedge and affine bounds are not flattened or widened',tightened['declaration']['physical_input_bounds']['a3']==(F(1,10),F(1,5)) and tightened['declaration']['physical_input_bounds']['d_W']==(70,90) and tightened['declaration']['physical_input_bounds']['source_x']==(1,2))
        check('native affine box is recorded separately from narrowed cell',tightened['declaration']['full_native_affine_box']==carrier.NATIVE_AFFINE_BOX)
        check('additional source restrictions remain bound obligations',tightened['declaration']['source_extra_constraints_remain_candidate_obligations'] and tightened['declaration']['source_fingerprint']==k._fingerprint(narrow))
        check('tightened source replay succeeds',k.verify_flat_terminal_reference(narrow,tightened))
        check('foreign source fingerprint fails replay',not k.verify_flat_terminal_reference(graph,tightened))
        sparse_keys=((1,1),(0,0));sparse=k.compile_flat_terminal_reference(graph,row_keys=sparse_keys)
        check('sparse caller row ordering retained',sparse['declaration']['row_keys']==sparse_keys and tuple(b['row_key'] for b in sparse['declaration']['row_bindings'])==sparse_keys)
        check('sparse actual caller replay succeeds',k.verify_flat_terminal_reference(graph,sparse,row_keys=sparse_keys))
        check('sparse row certificate cannot self-select another request',not k.verify_flat_terminal_reference(graph,sparse))
        for mutation in ('equality','guard','clock','output','native_glass','broad_bound'):
            bad=deepcopy(graph)
            if mutation=='equality':bad.equalities=bad.equalities[1:]
            elif mutation=='guard':bad.inequalities=bad.inequalities[1:]
            elif mutation=='clock':bad.dt=F(1,19)
            elif mutation=='output':bad.output_indices[0]=tuple(reversed(bad.output_indices[0]))
            elif mutation=='native_glass':bad.priors[9]=replace(bad.priors[9],lower=BoundValue('rational',F(13,10)))
            else:bad.rational_bounds[12]=(49,200)
            result=k.compile_flat_terminal_reference(bad)
            check('changed original '+mutation+' refused',result['status']=='unresolved' and result['dag'] is None)
        capped=k.compile_flat_terminal_reference(graph,max_nodes=0)
        check('source node cap gives no partial usable DAG',capped['status']=='unresolved' and capped['dag'] is None)
        for flag in ('terminal_glass_retained','actual_source_and_row_association_verified'):
            corrupt=deepcopy(compiled);corrupt['declaration'][flag]=1
            check('typed replay rejects Boolean alias '+flag,not k.verify_flat_terminal_reference(graph,corrupt))
        corrupt=deepcopy(compiled);corrupt['declaration']['reference_substitution']=('a2',F(0))
        check('reference physical prism mutation rejected',not k.verify_flat_terminal_reference(graph,corrupt))
        corrupt=deepcopy(compiled);corrupt['declaration']['row_bindings'][0]['actual_output_index']=graph.output_indices[0][1]
        check('reference row/axis association mutation rejected',not k.verify_flat_terminal_reference(graph,corrupt))
        corrupt=deepcopy(compiled);corrupt['declaration']['physical_existence_proved']=True
        check('invented source feasibility rejected',not k.verify_flat_terminal_reference(graph,corrupt))
        old=compiled['dag'];wrong_nodes=list(old.nodes);index=next(i for i,node in enumerate(wrong_nodes) if node.op=='constant')
        wrong_nodes[index]=arithmetic.Node('constant',value=F(123))
        corrupt=dict(compiled,dag=arithmetic.ExpressionDAG(tuple(wrong_nodes),old.input_names,old.outputs))
        check('modified actual expression rejected',not k.verify_flat_terminal_reference(graph,corrupt))
        full=k.compile_flat_terminal_reference(build_reduced_transfer_graph(200))
        check('full200 source compiles symbolically',full['status']=='ready')
        check('full200 exact reference declaration counts',full['node_count']==161154 and len(full['carrier']['dag'].nodes)==94750 and len(full['declaration']['row_bindings'])==400 and len(full['dag'].input_names)==18)
        check('full200 reference dependency declarations preserve all prisms',all('n3' in full['declaration']['reference_input_dependencies'][b['reference_output']] and not set(full['declaration']['reference_input_dependencies'][b['reference_output']])&set(k.TERMINAL_ROTOR_NAMES) for b in full['declaration']['row_bindings']))

    paths=['risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'paper/FLAT_TERMINAL_REFERENCE_SOURCE_V18_2026_09_27.md',
        'experiments/flat_terminal_reference_source_v18_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'risley_lattice/output_transmission_margins_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py',
        'paper/TERMINAL_HARMONIC_CUT_V17_2026_09_27.md',
        'paper/CENTER_EXTENSION_COMPILER_2026_09_27.md',
        'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md']
    result=dict(status='PASS',check_count=len(checks),checks=checks,generic_exact_substitution_probes=generic_probes,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        full200_node_count=full['node_count'],original_extension_node_count=len(full['carrier']['dag'].nodes),
        full200_reference_rows=len(full['declaration']['row_bindings']),retained_physical_inputs=18,
        terminal_rotor_ancestors_eliminated=True,terminal_glass_retained=True,
        actual_source_and_row_association_verified=True,original_fifteen_degree_membership_verified=False,
        qualifying_output_premise_verified=False,actual_optical_exclusion_proved=False,
        useful_whole_cell_confinement_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,physical_rotor_evaluations=0)
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/flat_terminal_reference_source_v18.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:result[name] for name in ('status','check_count','generic_exact_substitution_probes','full200_node_count','full200_reference_rows','retained_physical_inputs')}))


if __name__=='__main__':main()
