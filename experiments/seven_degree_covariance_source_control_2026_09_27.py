"""Generic derivative identities plus symbolic-only canonical source controls."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import seven_degree_covariance_source_2026_09_27 as source
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice.algebraic_graph import Polynomial, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph


def main():
    checks = []
    def check(label, condition):
        assert condition, label
        checks.append(label)

    # Explicitly nonoptical exact derivative fixture.
    b = arithmetic.ExpressionBuilder()
    x, y = b.input('x'), b.input('y')
    f = ((1+x).sqrt()+1/(2+y))*x*y+x.square()
    original = b.freeze({'f': f})
    builder = source._copy_builder(original, 10000)
    gradient = source._symbolic_gradients(builder, original, (f.index,), ('x','y'))[f.index]
    compiled = builder.freeze({'f': arithmetic.Expr(builder, f.index), 'dx': gradient[0], 'dy': gradient[1]})
    values = arithmetic.evaluate_dag(compiled, {'x':3, 'y':2})
    check('generic radical rational value exact', values['output_intervals']['f']==(F(45,2),F(45,2)))
    check('generic radical rational dx exact', values['output_intervals']['dx']==(12,12))
    check('generic radical rational dy exact', values['output_intervals']['dy']==(F(51,8),F(51,8)))
    check('generic derivative keeps entire original prefix', compiled.nodes[:len(original.nodes)]==original.nodes)
    bad = arithmetic.ExpressionBuilder()
    t = bad.input('t')
    bad.constant(-1).sqrt()
    product = t.square()
    bad_original = bad.freeze({'f':product})
    bad_builder = source._copy_builder(bad_original,10000)
    d = source._symbolic_gradients(bad_builder,bad_original,(product.index,),('t',))[product.index][0]
    bad_dag = bad_builder.freeze({'derivative':d})
    check('unused original bad domain is not canceled away', arithmetic.evaluate_dag(bad_dag,{'t':1})['status']=='unresolved')

    forbidden = AssertionError('Optical numerical operations forbidden in symbolic control')
    patches = [patch.object(ReducedTransferGraph,name,side_effect=forbidden)
               for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'), (arithmetic,'evaluate_dag'),
        (smooth,'evaluate_smooth_dag'), (smooth,'enclose_taylor'))]
    for p in patches: p.start()
    try:
        graph = build_reduced_transfer_graph(3)
        before = source._fingerprint(graph)
        c = source.compile_seven_degree_covariance_source(graph)
        check('actual covariance source compiles', c['status']=='ready')
        d = c['declaration']
        check('actual source reconstruction replays', source.verify_seven_degree_covariance_source(graph,c))
        check('all18 physical inputs retained', len(c['dag'].input_names)==18 and d['all18_inputs_symbolic'])
        check('all4 full native affine inputs remain free', d['input_bounds'][-4:]==source.NATIVE_AFFINE_BOX)
        check('all samples map original axis outputs', all(b['actual_output_index']==graph.output_indices[k][0] for k,b in enumerate(d['sample_bindings'])))
        check('source gain is actual affine source coefficient', all(b['gain_coefficient']==f'A_{k}_0_2' for k,b in enumerate(d['sample_bindings'])))
        check('unit rotors never divide by wedge', d['zero_wedges_never_divided_out'])
        check('source normalized coordinate is declared', d['source_derivative_coordinate']=='z=source_axis/d_W')
        check('sine wedge coordinate chain is declared', d['wedge_derivative_coordinates']=='v_j=c_j*a_j/sqrt(1+a_j^2)')
        check('original full coefficient prefix retained', c['dag'].nodes[:c['source']['node_count']]==c['source']['dag'].nodes)
        check('no source or derivative clipping', all(n.op not in ('minimum','maximum') for n in c['dag'].nodes))
        check('sample schema has three aligned design and response columns', len(d['sample_outputs'])==3 and all(len(u)==len(r)==3 for u,S,r in d['sample_outputs']))
        check('no numerical or inverse criterion claimed', not d['numerical_positivity_proved'] and not d['covariance_positive_proved'] and not d['inverse_recovery_proved'])
        check('outside seven-degree region remains unresolved', d['domain_outside_seven_degree_intersection_unresolved'])
        other = source.compile_seven_degree_covariance_source(graph,axis=1,sample_indices=(2,0),wedge_scales=(1,2,3))
        check('other axis and reordered sparse samples compile',other['status']=='ready' and other['declaration']['sample_indices']==(2,0))
        check('Y uses its own exact source coefficient',all(b['gain_coefficient']==f"A_{b['sample']}_1_3" for b in other['declaration']['sample_bindings']))
        check('sparse axis scale context replays',source.verify_seven_degree_covariance_source(graph,other,axis=1,sample_indices=(2,0),wedge_scales=(1,2,3)))
        check('default context cannot reuse sparse proof',not source.verify_seven_degree_covariance_source(graph,other))
        check('scale change cannot reuse derivative proof',not source.verify_seven_degree_covariance_source(graph,c,wedge_scales=(1,1,2)))
        for field,value in (('covariance_positive_proved',True),('zero_wedges_never_divided_out',1),('sample_outputs',()),('input_bounds',())):
            forged=deepcopy(c);forged['declaration'][field]=value
            forged['fingerprint']=source._digest(forged['declaration'])
            check('reject self-hashed declaration '+field,not source.verify_seven_degree_covariance_source(graph,forged))
        narrowed=deepcopy(graph)
        narrowed.rational_bounds[3]=(-F(1,16),F(1,16))
        narrowed.rational_bounds[12]=(F(100),F(110))
        nc=source.compile_seven_degree_covariance_source(narrowed)
        check('narrow nonlinear source but retain full native affine outer fiber',nc['declaration']['input_bounds'][3]==(-F(1,16),F(1,16)) and nc['declaration']['input_bounds'][-4:]==source.NATIVE_AFFINE_BOX and nc['declaration']['source_affine_bounds'][0]==(100,110))
        check('narrow source cannot attach old proof',not source.verify_seven_degree_covariance_source(narrowed,c))
        added=deepcopy(graph)
        added.inequalities.append(Constraint('additional_source_position',Polynomial.variable(16),'ge'))
        check('added source guard prevents replay',not source.verify_seven_degree_covariance_source(added,c))
        for kwargs in ({'axis':True},{'sample_indices':(0,0)},{'wedge_scales':(1,0,1)},{'max_nodes':10}):
            rejected=source.compile_seven_degree_covariance_source(graph,**kwargs)
            check('invalid request safely refuses '+str(kwargs),rejected['status']=='unresolved' and rejected['dag'] is None)
        check('source unchanged by symbolic construction',source._fingerprint(graph)==before)
        full=source.compile_seven_degree_covariance_source(build_reduced_transfer_graph(200))
        check('full200 actual covariance expressions construct',full['status']=='ready')
        check('full200 no observation inputs',len(full['dag'].input_names)==18 and len(full['declaration']['sample_outputs'])==200)
        shape=dict(coefficient_source_nodes=full['source']['node_count'],covariance_source_nodes=full['node_count'],physical_inputs=18,axis_samples=200)
    finally:
        for p in reversed(patches):p.stop()
    files=('risley_lattice/seven_degree_covariance_source_2026_09_27.py',
           'risley_lattice/seven_degree_coefficients_2026_09_27.py',
           'risley_lattice/center_expression_arithmetic_2026_09_27.py',
           'paper/SEVEN_DEGREE_COVARIANCE_SOURCE_2026_09_27.md',
           'experiments/seven_degree_covariance_source_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,full200=shape,
        generic_derivative_values_evaluated=True,optical_records_instantiated=0,
        optical_states_evaluated=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        covariance_positivity_proved=False,seven_degree_inverse_proved=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_covariance_source_control.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=shape)))


if __name__=='__main__':main()
