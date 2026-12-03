"""Abstract arithmetic and actual-source symbolic controls; no optical values."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial
from risley_lattice import seven_degree_residual_minorant_v13_2026_09_27 as source
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice.seven_degree_profile_feedback_v12_2026_09_27 import global_minorant_profile_bound
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    checks=[];probes=0
    def check(label,condition):
        assert condition,label
        checks.append(label)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False

    # Independent exact polynomial comparisons over a genuinely varying H.
    b=arithmetic.ExpressionBuilder();h=b.input('h');x=b.input('x')
    dag=b.freeze({'f':3+(1+h)*x+2*x.square()+h.square()})
    box={'h':(-F(1,4),F(1,4)),'x':(-F(1,8),F(1,8))};anchor={'x':F(0)}
    c=partial.certify_partial_minorant(dag,box,output_name='f',inner_names=('x',),anchor=anchor)
    m=c['minorant']
    check('whole-H partial Taylor is ready',c['status']=='ready')
    check('outer interval unchanged in base evaluation',c['base_inputs']['h']==box['h'])
    check('inner anchor only becomes singleton',c['base_inputs']['x']==(0,0))
    check('base gradient retains outer variation',m['base_gradient_intervals']['x']==(F(3,4),F(5,4)))
    check('midpoint slope exact',m['coefficients']=={'x':F(1)})
    check('slope error sign retained',m['slope_error_lower']==-F(1,32))
    check('half-second used once',m['half_second_remainder_interval']==(0,F(1,32)))
    check('expected exact lower affine constant',m['constant']==F(95,32))
    check('fresh generic replay',partial.verify_partial_minorant(dag,box,c,output_name='f',inner_names=('x',),anchor=anchor))
    for H,X in product((F(j,16) for j in range(-4,5)),(F(j,32) for j in range(-4,5))):
        assert 3+(1+H)*X+2*X*X+H*H>=m['constant']+m['coefficients']['x']*X
        probes+=1
    check('81 independent polynomial comparisons',probes==81)
    custom=partial.certify_partial_minorant(dag,box,output_name='f',inner_names=('x',),anchor=anchor,coefficients={'x':2})
    check('caller fixed slope still certified',custom['status']=='ready' and custom['minorant']['coefficients']=={'x':2})
    check('changed requested slope refuses replay',not partial.verify_partial_minorant(dag,box,custom,output_name='f',inner_names=('x',),anchor=anchor))
    altered=dict(box,h=(-F(1,8),F(1,8)))
    check('changed outer domain refuses replay',not partial.verify_partial_minorant(dag,altered,c,output_name='f',inner_names=('x',),anchor=anchor))
    check('changed anchor refuses replay',not partial.verify_partial_minorant(dag,box,c,output_name='f',inner_names=('x',),anchor={'x':F(1,16)}))
    bad=deepcopy(c);bad['minorant']['constant']+=1
    check('changed affine lower proof refused',not partial.verify_partial_minorant(dag,box,bad,output_name='f',inner_names=('x',),anchor=anchor))
    bad=deepcopy(c);bad['all_outer_intervals_retained']=1
    check('Boolean numeric alias refused by canonical digest',not partial.verify_partial_minorant(dag,box,bad,output_name='f',inner_names=('x',),anchor=anchor))
    b2=arithmetic.ExpressionBuilder();v=b2.input('v');concave=b2.freeze({'f':1-v.square()})
    cc=partial.certify_partial_minorant(concave,{'v':(-F(1,8),F(1,8))},output_name='f',inner_names=('v',),anchor={'v':0})
    check('negative quadratic remainder not dropped',cc['minorant']['constant']==F(63,64))
    check('resource exhaustion has no usable minorant',partial.certify_partial_minorant(dag,box,output_name='f',inner_names=('x',),anchor=anchor,max_jet_entries=0)['minorant'] is None)
    badb=arithmetic.ExpressionBuilder();z=badb.input('z');badb.constant(0).reciprocal();badsource=badb.freeze({'f':z+1})
    check('unused original reciprocal domain retained',partial.certify_partial_minorant(badsource,{'z':(-1,1)},output_name='f',inner_names=('z',),anchor={'z':0})['status']=='unresolved')
    for kwargs in ({'anchor':{'x':1}},{'inner_names':('x','x')},{'inputs':dict(box,x=0.1)},{'coefficients':{'x':True}}):
        args=dict(inputs=box,output_name='f',inner_names=('x',),anchor=anchor);args.update(kwargs)
        check('invalid generic request refused '+str(kwargs),refuses(lambda:partial.certify_partial_minorant(dag,**args)))

    # Actual five-inner/13-outer dimensions but a purely abstract affine DAG.
    b3=arithmetic.ExpressionBuilder();hs=[b3.input('h'+str(j)) for j in range(13)];xs=[b3.input('x'+str(j)) for j in range(5)]
    slopes=(F(1,64),)*5;f=b3.constant(F(1,64))
    for H in hs:f=f+H
    for X,s in zip(xs,slopes):f=f+s*X
    abstract=b3.freeze({'f':f})
    abstractbox={**{'h'+str(j):(-F(1,65536),F(1,65536)) for j in range(13)},**{'x'+str(j):(-1,1) for j in range(5)}}
    ac=partial.certify_partial_minorant(abstract,abstractbox,output_name='f',inner_names=tuple('x'+str(j) for j in range(5)),anchor={'x'+str(j):0 for j in range(5)})
    check('all13 abstract outer directions contribute',ac['minorant']['constant']==F(1011,65536))
    # Complete this abstract record by the32 rows (3/8)*support_normal.x.
    # Their sup difference is exactly(3/8)*[||A||1/8+||p||infinity].
    # They vanish at the anchor; the additional f row has residual1/64.
    context=dict(outer_box=tuple(abstractbox['h'+str(j)] for j in range(13)),inner_box=((-1,1),)*5,anchor_outer=(0,)*13,anchor_inner=(0,)*5,
        anchor_distance=50,sign_margin=F(1,8),anchor_residual=F(1,64),outer_variation=F(13,65536),allowance=F(1,1000),source_tag='generic only')
    feedback=global_minorant_profile_bound(context,slopes,ac['minorant']['constant'])
    check('generic original-box interval alone cannot exclude',feedback['original_box_lower']<0)
    check('new generic minorant feeds strict conditional feedback',feedback['profile_lower']>context['allowance'])
    check('generic feedback keeps optical source unverified',not feedback['source_binding_verified'])
    check('generic feedback uses a valid nonzero anchor residual and transport',feedback['profile_lower']==F(499,65536))
    normals=[tuple(F(3,64)*s for s in signs)+tuple(F(3,8)*(s if axis==j else 0) for j in (0,1))
        for signs in product((-1,1),repeat=3) for axis in (0,1) for s in (-1,1)]
    for X in ((1,-2,3,4,-5),(0,0,0,1,1),(1,1,1,0,0)):
        assert max(sum(a*x for a,x in zip(n,X)) for n in normals)==F(3,8)*(sum(abs(F(x)) for x in X[:3])/8+max(abs(F(x)) for x in X[3:]))
    check('generic stable record realizes anchor weighted norm',len(normals)==32)

    # Pure interval-domain binding, no optical graph or forward operation.
    domain={name:(-1,1) for name in source.NATIVE_ORDER_NAMES};domain['d_W']=(50,200);domain['gap']=(2,15)
    anchor5=dict.fromkeys(source.INNER_NAMES,F(0))
    anchor13=tuple(F(300) if name=='d_W' else F(0) for name in source.OUTER_NAMES)
    ctx=dict(context,outer_box=tuple(domain[name] for name in source.OUTER_NAMES),inner_box=tuple(domain[name] for name in source.INNER_NAMES),anchor_outer=anchor13,anchor_distance=300)
    dc=source.bind_feedback_domain(domain,anchor5,ctx)
    check('anchor outside candidate H remains permitted',dc['context']['anchor_distance']==300)
    check('feedback binder names exact chart order',dc['outer_names']==source.OUTER_NAMES and dc['inner_names']==source.INNER_NAMES)
    check('feedback binder does not invent sign or variation proofs',not dc['anchor_sign_design_verified'] and not dc['outer_variation_verified'])
    for changed in (dict(ctx,anchor_distance=200),dict(ctx,inner_box=((-F(1,2),F(1,2)),)*5),dict(ctx,outer_box=tuple(reversed(ctx['outer_box']))),dict(ctx,anchor_inner=(F(1,2),0,0,0,0))):
        check('mismatched feedback domain or anchor refused '+str(len(checks)),refuses(lambda:source.bind_feedback_domain(domain,anchor5,changed)))

    check('rational sine cap contains full seven degrees',F(11,90)<source.SINE_CAP)
    check('rational sine cap maps within old tangent cap',65*source.SINE_CAP**2<1)
    for A,t,expected in ((F(3,5),F(3,4),True),(F(3,5),F(2,3),False),(-F(3,5),-F(3,4),True),(-F(3,5),-F(4,5),False),(F(0),F(0),True),(-F(1,2),F(0),True),(F(0),-F(1,2),False)):
        check('signed nonlinear chart exact '+str((A,t)),source.sine_tangent_leq(A,t)==expected)

    forbidden=AssertionError('Optical numerical operations forbidden')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden) for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'),(arithmetic,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),
        (smooth,'enclose_taylor'),(partial,'certify_partial_minorant'),
        (source,'certify_residual_minorant'),(source,'certify_residual_profile_feedback'))]
    for p in patches:p.start()
    try:
        graph=build_reduced_transfer_graph(2)
        weights=(((1,1),F(1,2)),((0,0),-F(1,2)))
        compiled=source.compile_residual_minorant_source(graph,row_weights=weights)
        check('actual source symbolic compilation ready',compiled['status']=='ready')
        d=compiled['declaration']
        check('actual source replay succeeds without evaluations',source.verify_residual_minorant_source(graph,compiled,row_weights=weights))
        check('all18 plus two formal data inputs',len(compiled['dag'].input_names)==20 and set(source.NATIVE_ORDER_NAMES)<=set(compiled['dag'].input_names))
        check('physical sine chart replaces tangent inputs',all(name not in compiled['dag'].input_names for name in ('a1','a2','a3')))
        check('all13 outer and five inner inputs retained',d['all13_outer_parameters_retained'] and d['all18_parameters_retained'])
        check('actual reordered rows retain exact associations',tuple((r['row_key'],r['actual_output_index']) for r in d['row_bindings'])==(((1,1),graph.output_indices[1][1]),((0,0),graph.output_indices[0][0])))
        check('formal target names are explicit',d['target_input_names']==('residual:y:1:1','residual:y:0:0'))
        check('weight normalization is exact',d['weight_l1']==1)
        check('all original domains translated',len(d['translated_node_indices'])==d['original_source_node_count'] and d['all_original_nodes_translated'])
        check('extra physical constraints remain restrictions',d['source_extra_constraints_are_retained_restrictions'])
        check('no actual inverse or numerical exclusion claim',not d['useful_optical_exclusion_proved'] and not d['physical_existence_proved'])
        check('native binary glass endpoints preserved',d['physical_input_bounds']['n1']==(F(1.3),F(1.8)))
        for field,value in (('all18_parameters_retained',1),('weight_l1',0),('outer_names',()),('chart_source_tangent_bounds',{})):
            corrupt=deepcopy(compiled);corrupt['declaration'][field]=value;corrupt['fingerprint']=source._digest(corrupt['declaration'])
            check('self-hashed metadata corruption refused '+field,not source.verify_residual_minorant_source(graph,corrupt,row_weights=weights))
        changed=(((1,1),-F(1,2)),((0,0),F(1,2)))
        check('changed row weights refuse replay',not source.verify_residual_minorant_source(graph,compiled,row_weights=changed))
        added=deepcopy(graph);added.inequalities.append(Constraint('v13extra',Polynomial.variable(16),'ge'))
        check('additional source restriction binds replay',not source.verify_residual_minorant_source(added,compiled,row_weights=weights))
        narrowed=deepcopy(graph);narrowed.rational_bounds[3]=(F(1,8),F(1,8))
        empty=source.compile_residual_minorant_source(narrowed,row_weights=weights)
        check('empty sine-chart source intersection yields no DAG',empty['status']=='unresolved' and empty['dag'] is None)
        for request in (dict(row_weights=(((0,0),F(2)),)),dict(row_weights=(((0,0),F(1,2)),((0,0),F(1,2)))),dict(row_weights=weights,max_nodes=10)):
            refused=source.compile_residual_minorant_source(graph,**request)
            check('invalid source request gives no partial DAG '+str(len(checks)),refused['status']=='unresolved' and refused['dag'] is None)
        full_weights=tuple(((k,a),F((-1)**a,400)) for k in range(200) for a in (0,1))
        full=source.compile_residual_minorant_source(build_reduced_transfer_graph(200),row_weights=full_weights)
        check('full200 source-only formal record compiles',full['status']=='ready')
        check('all400 target symbols are uninstantiated',len(full['declaration']['row_bindings'])==400 and len(full['dag'].input_names)==418)
        shape=dict(coefficient_nodes=full['declaration']['original_source_node_count'],residual_nodes=full['node_count'],physical_inputs=18,formal_targets=400,actual_output_rows=400)
    finally:
        for p in reversed(patches):p.stop()
    files=('risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'risley_lattice/seven_degree_residual_minorant_v13_2026_09_27.py',
        'risley_lattice/seven_degree_coefficients_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESIDUAL_MINORANT_V13_2026_09_27.md',
        'experiments/seven_degree_residual_minorant_v13_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_polynomial_probes=probes,
        full200=shape,optical_records=0,optical_states=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        actual_optical_minorant_evaluations=0,actual_optical_exclusions_proved=0,
        numerical_optical_entrypoints_scope='source review only, patched forbidden during source controls',
        full18_inverse_proved=False,source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_residual_minorant_v13_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=shape)))


if __name__=='__main__':main()
