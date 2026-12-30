"""Independent generic and symbolic-only audit of the v15 combined-row gate."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import joint_row_minorant_v15_2026_09_27 as gate
from risley_lattice import seven_degree_joint_rows_v15_2026_09_27 as source
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial
from risley_lattice import affine_corner_minorant_v14_2026_09_27 as corners
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False
    b=arithmetic.ExpressionBuilder()
    names=('x','y','z','h','d','g','p','q')
    v={name:b.input(name) for name in names}
    # This is a generic polynomial/radical DAG, not an optical specialization.
    shared=(1+v['h'].square()).sqrt()+(v['d']-v['g'])*v['h']+v['p']+2*v['q']
    dag=b.freeze({'first':shared+3+v['x'].square(),'second':shared-1+v['y'].square()})
    box=dict(x=(-F(1,4),F(1,4)),y=(-F(1,2),F(1,2)),z=(-F(1,3),F(1,3)),
        h=(-F(1),F(1)),d=(F(2),F(4)),g=(F(1),F(3)),p=(-F(2),F(3)),q=(-F(3),F(2)))
    proposal=dict(row_ids=('alpha','beta'),row_weights=(F(1,2),-F(1,2)),common_slopes=(F(0),)*5)
    args=dict(row_ids=('alpha','beta'),row_outputs=('first','second'),
        affine_names=('d','g','p','q'),retained_affine_names=('p','q'),
        wedge_names=('x','y','z'),wedge_anchor=dict(x=F(0),y=F(0),z=F(0)))
    c=gate.certify_joint_row_proposal(dag,box,proposal,**args)
    check('distinct radical/quadratic fixture verified',c['status']=='ready')
    check('collected sharp zero-slope intercept is15/8',c['minorant']['constant']==F(15,8))
    check('both full variants checked',c['corner_calls']==32 and len(c['variant_certificates'])==2)
    grouped=next(x['certificate']['combination']['constant'] for x in c['variant_certificates'] if x['output_name']==gate.FACTORED)
    check('collection improves retained grouped certificate',c['minorant']['constant']>grouped)
    check('original guarded prefix and input names preserved',c['weighted_program']['dag'].nodes[:len(dag.nodes)]==dag.nodes and c['weighted_program']['dag'].input_names==dag.input_names)
    check('fresh distinct-fixture replay',gate.verify_joint_row_proposal(dag,box,proposal,c,**args))
    slopes=(F(1,8),-F(1,16),F(0),F(1,32),-F(1,64))
    sloped=dict(proposal,common_slopes=slopes)
    a=gate.certify_joint_row_proposal(dag,box,sloped,**args)
    expected=F(15,8)-F(1,32)-F(1,32)-F(3,32)-F(3,64)
    check('nonzero common plane uses wedge and source support',a['minorant']['constant']==expected)
    check('same slopes used by both variants',all(dict(x['certificate']['combination']['wedge_slopes'],
        **x['certificate']['combination']['source_slopes'])==a['minorant']['coefficients'] for x in a['variant_certificates']))
    comparisons=0
    for x,y,z,p,q in product(*[(lo,(lo+hi)/2,hi) for lo,hi in (box[n] for n in ('x','y','z','p','q'))]):
        exact=2+(x*x-y*y)/2
        lower=a['minorant']['constant']+sum(k*t for k,t in zip(slopes,(x,y,z,p,q)))
        assert lower<=exact
        comparisons+=1
    check('243 exact comparisons of independent combined polynomial',comparisons==243)
    limited=gate.certify_joint_row_proposal(dag,box,proposal,**args,max_corner_calls=31)
    check('31-call cap retains grouped full16 only',limited['status']=='ready' and limited['corner_calls']==16 and limited['minorant']['constant']==grouped)
    short=gate.certify_joint_row_proposal(dag,box,proposal,**args,max_corner_calls=0)
    check('zero-call cap yields no partial certificate',short['status']=='unresolved' and short['minorant'] is None)
    collection_failed=gate.certify_joint_row_proposal(dag,box,proposal,**args,max_polynomial_operations=0)
    check('collection exhaustion cannot erase grouped proof',collection_failed['status']=='ready' and collection_failed['minorant']['constant']==grouped)
    bad_box=dict(box,y=(-F(3,4),F(3,4)))
    check('whole original box bound into replay',not gate.verify_joint_row_proposal(dag,bad_box,proposal,c,**args))
    bad=deepcopy(c);bad['variant_certificates'][0]['certificate']['corner_proofs']=bad['variant_certificates'][0]['certificate']['corner_proofs'][:-1]
    check('missing corner invalidates replay',not gate.verify_joint_row_proposal(dag,box,proposal,bad,**args))
    bad=deepcopy(c);bad['minorant']['selected_variant']=gate.FACTORED
    check('variant substitution invalidates replay',not gate.verify_joint_row_proposal(dag,box,proposal,bad,**args))
    bad=deepcopy(c);bad['enclosure_provenance_verified']=1
    check('boolean/integer provenance substitution refused',not gate.verify_joint_row_proposal(dag,box,proposal,bad,**args))
    for weights in ((F(2,3),-F(2,3)),(0.5,-0.5),(True,0)):
        check('invalid proposal rejected '+str(weights),refuses(lambda:gate.certify_joint_row_proposal(dag,box,dict(proposal,row_weights=weights),**args)))
    # A canceled invalid radical remains part of the source's value domain.
    bbad=arithmetic.ExpressionBuilder();iv={name:bbad.input(name) for name in names}
    radical=iv['h'].sqrt()
    invalid=bbad.freeze({'first':radical+1,'second':radical-1})
    ic=gate.certify_joint_row_proposal(invalid,box,proposal,**args)
    check('canceled inadmissible radical cannot be certified',ic['status']=='unresolved' and ic['minorant'] is None)
    # Actual optical sources are only compiled; all numeric paths are forbidden.
    failure=AssertionError('Independent audit forbids optical numerical execution')
    guards=[patch.object(ReducedTransferGraph,n,side_effect=failure) for n in ('evaluate','witness_from_theta','observation_constraints')]
    guards += [patch.object(obj,n,side_effect=failure) for obj,n in ((Polynomial,'evaluate'),
        (arithmetic,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),(smooth,'enclose_taylor'),
        (partial,'certify_partial_minorant'),(corners,'certify_affine_corner_minorant'),
        (gate,'certify_joint_row_proposal'),(source,'certify_joint_optical_proposal'))]
    for guard in guards:guard.start()
    try:
        graph=build_reduced_transfer_graph(3);keys=((2,0),(1,1),(0,1))
        compiled=source.compile_joint_optical_rows(graph,row_keys=keys)
        check('different three-row actual source compiles symbolically',compiled['status']=='ready')
        d=compiled['declaration']
        check('formal target count exactly matches selected rows',len(compiled['dag'].input_names)==21 and len(d['row_ids'])==3)
        check('48 corners retain actual physical ordering',sum(len(row['corners']) for row in compiled['corner_program']['declaration']['row_corner_bindings'])==48 and d['physical_prism_order_unchanged'])
        check('actual source replay without target data',source.verify_joint_optical_rows(graph,compiled,row_keys=keys))
        chosen=dict(row_ids=d['row_ids'],row_weights=(F(1,4),-F(1,2),F(1,4)),common_slopes=slopes)
        symbolic=source.compile_joint_optical_proposal(graph,compiled,chosen,row_keys=keys)
        check('nontrivial three-row symbolic combination ready',symbolic['status']=='ready' and symbolic['formal_targets_uninstantiated'])
        check('formal combination retains18 physical coordinates',compiled['declaration']['all18_parameters_retained'] and symbolic['weighted_program']['dag'].input_names==compiled['row_dag'].input_names)
        altered=deepcopy(compiled);altered['declaration']['row_bindings'][0]['target_input_name']=altered['declaration']['row_bindings'][1]['target_input_name']
        altered['fingerprint']=corners._digest(altered['declaration'])
        check('self-hashed target remapping refused',not source.verify_joint_optical_rows(graph,altered,row_keys=keys))
        check('different row subset cannot reuse symbolic proof',not source.verify_joint_optical_rows(graph,compiled,row_keys=tuple(reversed(keys))))
    finally:
        for guard in reversed(guards):guard.stop()
    paths=('risley_lattice/joint_row_minorant_v15_2026_09_27.py',
        'risley_lattice/seven_degree_joint_rows_v15_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'paper/SEVEN_DEGREE_JOINT_ROWS_V15_2026_09_27.md',
        'experiments/joint_row_source_independent_audit_v15_2026_09_27.py',
        'paper/JOINT_ROW_SOURCE_INDEPENDENT_AUDIT_V15_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_exact_comparisons=comparisons,
        grouped_generic_intercept=str(grouped),collected_generic_intercept='15/8',
        sloped_generic_intercept=str(expected),optical_numerical_evaluations=0,
        observations_instantiated=0,optical_source_gate_executed=False,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/joint_row_source_independent_audit_v15.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),collected='15/8')))


if __name__=='__main__':main()
