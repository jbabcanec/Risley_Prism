"""Automatic generic LP proposal and symbolic-only actual-source controls."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import joint_row_minorant_v15_2026_09_27 as joint
from risley_lattice import seven_degree_joint_rows_v15_2026_09_27 as source
from risley_lattice import affine_corner_minorant_v14_2026_09_27 as corners
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    from risley_lattice import joint_corner_weights_v15_2026_09_27 as selector
    checks=[]
    def check(label,value):
        assert value,label
        checks.append(label)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False
    b=arithmetic.ExpressionBuilder()
    inputs={n:b.input(n) for n in ('x','y','w')+tuple('h'+str(j) for j in range(11))+('d','g','p','q')}
    h=inputs['h0'];p=inputs['p'];r0=h.square()+p+1;r1=h.square()+p-1
    dag=b.freeze({'r0':r0,'r1':r1})
    box={n:(F(0),F(0)) for n in inputs}
    box.update(x=(-F(1),F(1)),y=(-F(1),F(1)),w=(-F(1),F(1)),h0=(-F(1),F(1)),
        d=(F(50),F(200)),g=(F(2),F(15)),p=(-F(5),F(5)),q=(-F(5),F(5)))
    rows=('r0','r1');ids=('abstract:r0','abstract:r1');affine=('d','g','p','q');wedges=('x','y','w');retained=('p','q')
    anchor=dict.fromkeys(wedges,F(0));Z={n:box[n] for n in affine}
    program=joint.compile_multirow_corners(dag,row_outputs=rows,affine_names=affine,affine_box=Z,retained_affine_names=retained)
    check('generic multirow carrier ready',program['status']=='ready')
    check('32 independent row corners retain common affine box',len(program['declaration']['row_corner_bindings'])==2 and all(len(r['corners'])==16 for r in program['declaration']['row_corner_bindings']))
    row_records=[]
    for row_id,bindings in zip(ids,program['declaration']['row_corner_bindings']):
        records=[]
        for corner in bindings['corners']:
            cert=partial.certify_partial_minorant(program['dag'],box,output_name=corner['output_name'],inner_names=wedges,anchor=anchor,coefficients=dict.fromkeys(wedges,F(0)))
            assert cert['status']=='ready'
            m=cert['minorant']
            records.append(dict(corner_bits=corner['corner_bits'],base_value_interval=m['base_value_interval'],
                base_gradient_intervals=tuple(m['base_gradient_intervals'][n] for n in wedges),
                half_second_remainder_interval=m['half_second_remainder_interval']))
        row_records.append((row_id,tuple(records)))
    # The abstract record may be completed by32 linear support rows realizing
    # the anchor norm. Their residual is zero at the anchor and they do not
    # depend on h. Thus rho=1,E=1 are honest in the optional profile context.
    outer=tuple('h'+str(j) for j in range(11))+('d','g')
    context=dict(outer_box=tuple(box[n] for n in outer),inner_box=tuple(box[n] for n in wedges+retained),
        anchor_outer=(F(0),)*11+(F(50),F(2)),anchor_inner=(F(0),)*5,anchor_distance=50,
        sign_margin=F(1,8),anchor_residual=1,outer_variation=1,allowance=F(1,4),source_tag='abstract polynomial record only')
    problem=selector.joint_corner_problem(context,tuple(Z.values()),(F(0),)*3,tuple(row_records))
    proposed=selector.propose_joint_weights(problem)
    proposal=proposed['proposal']
    check('LP supplies weights without manual choice',proposal is not None)
    check('LP selects exact canceling normalized weights',proposal['row_weights']==(F(1,2),-F(1,2)))
    check('LP selects one common zero slope vector',proposal['common_slopes']==(F(0),)*5)
    args=dict(row_ids=ids,row_outputs=rows,affine_names=affine,retained_affine_names=retained,wedge_names=wedges,wedge_anchor=anchor)
    cert=joint.certify_joint_row_proposal(dag,box,proposal,**args)
    check('automatic proposal receives fresh whole-product proof',cert['status']=='ready')
    variants={v['output_name']:v for v in cert['variant_certificates']}
    check('original grouped lower is one half',variants[joint.FACTORED]['certificate']['combination']['constant']==F(1,2))
    check('shared polynomial collection raises lower to one',cert['minorant']['constant']==1 and cert['minorant']['whole_box_lower']==1)
    check('all32 same-slope corner calls complete',cert['corner_calls']==32)
    check('collected exact scalar is constant one',cert['weighted_program']['collected_polynomial']==(((),F(1)),))
    check('raw whole source prefix remains',cert['weighted_program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('generic certificate does not invent optical provenance',not cert['source_binding_verified'] and not cert['rowwise_proposal_bound_used_as_proof'])
    check('actual generic proof replay',joint.verify_joint_row_proposal(dag,box,proposal,cert,**args))
    rogue=dict(proposal,solver_status='OPTIMAL',claimed_lower=10**30)
    same=joint.certify_joint_row_proposal(dag,box,rogue,**args)
    check('untrusted optimizer claims are ignored',same['minorant']==cert['minorant'])
    changed=dict(proposal,row_ids=tuple(reversed(ids)))
    check('foreign row ordering refused',refuses(lambda:joint.certify_joint_row_proposal(dag,box,changed,**args)))
    check('over-normalized weights refused',refuses(lambda:joint.certify_joint_row_proposal(dag,box,dict(proposal,row_weights=(1,-1)),**args)))
    wrong=deepcopy(cert);wrong['minorant']['constant']+=1
    check('forged final scalar bound refused',not joint.verify_joint_row_proposal(dag,box,proposal,wrong,**args))
    wrong=deepcopy(cert);wrong['whole_original_product_required']=1
    check('typed semantic corruption refused',not joint.verify_joint_row_proposal(dag,box,proposal,wrong,**args))
    limited=joint.certify_joint_row_proposal(dag,box,proposal,**args,max_corner_calls=16)
    check('bounded fallback retains full grouped proof',limited['status']=='ready' and limited['minorant']['constant']==F(1,2) and limited['corner_calls']==16)
    short=joint.certify_joint_row_proposal(dag,box,proposal,**args,max_corner_calls=15)
    check('partial corner budget yields no proof',short['status']=='unresolved' and short['minorant'] is None)
    uncollected=joint.certify_joint_row_proposal(dag,box,proposal,**args,max_polynomial_operations=0)
    check('collection cap keeps grouped alternative',uncollected['status']=='ready' and uncollected['minorant']['constant']==F(1,2) and uncollected['weighted_program']['collection_status']=='unresolved')
    # Shared nonpolynomial atoms cancel only as exact original node values.
    radical=(1+h.square()).sqrt();rdag=b.freeze({'r0':radical+p+1,'r1':radical+p-1})
    rc=joint.certify_joint_row_proposal(rdag,box,proposal,**args)
    check('shared nonlinear atom cancels exactly',rc['status']=='ready' and rc['minorant']['constant']==1)
    bad=arithmetic.ExpressionBuilder();v={n:bad.input(n) for n in inputs}
    bad.constant(0).reciprocal();bad_dag=bad.freeze({'r0':v['p']+1,'r1':v['p']-1})
    invalid=joint.certify_joint_row_proposal(bad_dag,box,proposal,**args)
    check('canceled unused original domain still refuses',invalid['status']=='unresolved' and invalid['minorant'] is None)
    # Collection can be worse than original grouping; retain both and select
    # only a complete valid certificate for the identical common plane.
    factored=b.freeze({'r0':(inputs['d']-inputs['g'])*h+1,'r1':b.constant(0)})
    same_box=dict(box,d=(3,3),g=(3,3));one=dict(proposal,row_weights=(F(1),F(0)))
    fc=joint.certify_joint_row_proposal(factored,same_box,one,**args)
    check('original grouping survives coefficient expansion loss',fc['status']=='ready' and fc['minorant']['constant']==1)

    forbidden=AssertionError('Optical numerical operations forbidden')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden) for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'),(arithmetic,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),(smooth,'enclose_taylor'),
        (partial,'certify_partial_minorant'),(corners,'certify_affine_corner_minorant'),
        (joint,'certify_joint_row_proposal'),(source,'certify_joint_optical_proposal'))]
    for pch in patches:pch.start()
    try:
        graph=build_reduced_transfer_graph(2);keys=((1,1),(0,0))
        actual=source.compile_joint_optical_rows(graph,row_keys=keys)
        check('actual source multirow compilation succeeds',actual['status']=='ready')
        check('source row and domain context replay',source.verify_joint_optical_rows(graph,actual,row_keys=keys))
        d=actual['declaration']
        check('all18 inputs and two formal targets retained',len(actual['dag'].input_names)==20 and d['all18_parameters_retained'])
        check('actual row IDs retain physical sample axis',d['row_ids']==('sample:1:axis:1','sample:0:axis:0'))
        check('proposal weights were never selected by carrier',d['proposal_weights_not_chosen'] and d['carrier_zero_weights_are_not_a_proposal'])
        check('all16 native shared corners per actual row',all(len(r['corners'])==16 for r in actual['corner_program']['declaration']['row_corner_bindings']))
        symbolic_proposal=dict(row_ids=d['row_ids'],row_weights=(F(1,2),-F(1,2)),common_slopes=(F(0),)*5)
        selected=source.compile_joint_optical_proposal(graph,actual,symbolic_proposal,row_keys=keys)
        check('final proposal compiles with no actual targets',selected['status']=='ready' and selected['formal_targets_uninstantiated'])
        check('source prefix retains all original value domains',selected['weighted_program']['dag'].nodes[:len(actual['row_dag'].nodes)]==actual['row_dag'].nodes)
        check('source compilation makes no numerical claim',selected['proposal_is_not_a_numerical_proof'] and not selected['physical_existence_proved'])
        corrupt=deepcopy(actual);corrupt['declaration']['row_ids']=tuple(reversed(d['row_ids']));corrupt['fingerprint']=corners._digest(corrupt['declaration'])
        check('self-hashed actual row relabeling refused',not source.verify_joint_optical_rows(graph,corrupt,row_keys=keys))
        check('default full rows cannot replay sparse source',not source.verify_joint_optical_rows(graph,actual))
        added=deepcopy(graph);added.inequalities.append(Constraint('v15extra',Polynomial.variable(16),'ge'))
        check('extra physical restriction binds source fingerprint',not source.verify_joint_optical_rows(added,actual,row_keys=keys))
        capped=source.compile_joint_optical_rows(graph,row_keys=keys,max_nodes=10)
        check('source node cap yields no usable DAG',capped['status']=='unresolved' and capped['dag'] is None)
        full=source.compile_joint_optical_rows(build_reduced_transfer_graph(200))
        check('full200 symbolic multirow source compiles',full['status']=='ready')
        check('400 formal targets and6400 row corners retained',len(full['dag'].input_names)==418 and len(full['declaration']['row_outputs'])==400 and sum(len(r['corners']) for r in full['corner_program']['declaration']['row_corner_bindings'])==6400)
        shape=dict(carrier_nodes=full['carrier']['node_count'],row_nodes=len(full['row_dag'].nodes),
            multirow_corner_nodes=full['node_count'],physical_inputs=18,formal_targets=400,actual_rows=400,row_corners=6400)
    finally:
        for pch in reversed(patches):pch.stop()
    paths=('risley_lattice/joint_row_minorant_v15_2026_09_27.py',
        'risley_lattice/seven_degree_joint_rows_v15_2026_09_27.py',
        'risley_lattice/joint_corner_weights_v15_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'paper/SEVEN_DEGREE_JOINT_ROWS_V15_2026_09_27.md',
        'experiments/seven_degree_joint_rows_v15_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,full200=shape,
        automatic_generic_weights=[str(v) for v in proposal['row_weights']],
        grouped_generic_lower='1/2',collected_generic_lower='1',
        optical_records=0,optical_states=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        actual_optical_minorant_evaluations=0,actual_optical_exclusions_proved=0,
        full18_inverse_proved=False,source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_joint_rows_v15_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=shape)))


if __name__=='__main__':main()
