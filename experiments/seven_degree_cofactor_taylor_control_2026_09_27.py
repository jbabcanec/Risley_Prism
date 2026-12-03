"""Symbolic optical source composition; every numerical entry point is forbidden."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import seven_degree_cofactor_taylor_2026_09_27 as source
from risley_lattice import seven_degree_coefficients_2026_09_27 as coefficients
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice import cofactor_taylor_2026_09_27 as gate
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    checks=[]
    def check(label,condition):
        assert condition,label
        checks.append(label)
    forbidden=AssertionError('Optical numeric operation forbidden in source control')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden)
             for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'),(arithmetic,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),
        (smooth,'enclose_taylor'),(gate,'enclose_cofactor_taylor'),
        (source,'enclose_cofactor_taylor'),(source,'_record_context'),
        (source,'enclose_seven_degree_cofactor_taylor'),
        (source,'verify_seven_degree_cofactor_taylor_enclosure'))]
    for p in patches:p.start()
    try:
        graph=build_reduced_transfer_graph(2)
        before=source._fingerprint(graph)
        support=(0,1,2,3,4)
        compiled=source.compile_seven_degree_cofactor_taylor(graph,support)
        check('actual source and formal circuit compile',compiled['status']=='ready')
        d=compiled['declaration']
        check('complete reconstruction replays',source.verify_seven_degree_cofactor_taylor(graph,compiled,support))
        check('unclipped source and exact four-affine scope retained',
              d['original_coefficients_unclipped'] and d['affine_bounds']==coefficients.NATIVE_AFFINE_BOX)
        check('seven-degree source intersection is explicit',
              d['input_bounds'][3]==(-F(1,8),F(1,8)) and d['input_bounds'][-1]==(-F(15,32),F(15,32)))
        check('uncovered full-prior region is not discarded',
              d['domain_outside_intersection_must_remain_unresolved'] and not d['full_prior_coverage_proved'])
        check('data values remain uninstantiated formal inputs',
              d['formal_data_uninstantiated'] and len(d['formal_target_names'])==4 and compiled['optical_records_instantiated']==0)
        check('prior support is bound to the actual native band',
              d['support_bindings'][-1]==dict(kind='native_prior',affine_coordinate=0,bounds=(F(50),F(200))))
        check('source DAG is the original cofactor prefix',
              compiled['program']['dag'].nodes[:compiled['source']['node_count']]==compiled['source']['dag'].nodes)
        check('all coefficient source nodes are free of clipping',
              all(n.op not in ('minimum','maximum') for n in compiled['source']['dag'].nodes))
        check('only C and cofactors selected for differentiation',
              d['selected_smooth_outputs']==gate.SELECTED_OUTPUTS)
        check('positive analytic guards are not numerical success',
              d['original_domain_bounds_are_not_interval_evaluation'] and not d['numerical_Taylor_success_proved'])
        check('no physical or native existence inference',
              not d['physical_existence_proved'] and not d['native_angular_membership_proved'])
        changed=deepcopy(graph)
        changed.rational_bounds[3]=(-F(1,16),F(1,16))
        changed.rational_bounds[12]=(F(100),F(110))
        narrow=source.compile_seven_degree_cofactor_taylor(changed,support)
        check('narrow source coordinates recorded without affine fixing',
              narrow['declaration']['input_bounds'][3]==(-F(1,16),F(1,16)) and
              narrow['declaration']['source_affine_bounds'][0]==(100,110) and
              narrow['declaration']['affine_bounds']==coefficients.NATIVE_AFFINE_BOX)
        check('source restriction cannot attach to old program',
              not source.verify_seven_degree_cofactor_taylor(changed,compiled,support))
        added=deepcopy(graph)
        added.inequalities.append(Constraint('source_extra',Polynomial.variable(16),'ge'))
        extra=source.compile_seven_degree_cofactor_taylor(added,support)
        check('additional source restrictions remain obligations',
              extra['status']=='ready' and extra['declaration']['source_extra_constraints_not_certified_by_upper'])
        check('extra guard rebinds source identity',not source.verify_seven_degree_cofactor_taylor(added,compiled,support))
        sparse_keys=((1,1),)
        sparse_support=(0,1,2,3,4)
        sparse=source.compile_seven_degree_cofactor_taylor(graph,sparse_support,row_keys=sparse_keys,profile_threshold=F(1,8))
        check('sparse row and threshold bind caller context',
              source.verify_seven_degree_cofactor_taylor(graph,sparse,sparse_support,row_keys=sparse_keys,profile_threshold=F(1,8)) and
              not source.verify_seven_degree_cofactor_taylor(graph,sparse,sparse_support))
        for field,value in (('full_prior_coverage_proved',True),('physical_existence_proved',True),
                            ('support_bindings',()),('input_bounds',())):
            forged=deepcopy(compiled);forged['declaration'][field]=value
            forged['fingerprint']=source._digest(forged['declaration'])
            check('reject self-hashed declaration '+field,
                  not source.verify_seven_degree_cofactor_taylor(graph,forged,support))
        check('negative threshold refused',source.compile_seven_degree_cofactor_taylor(graph,support,profile_threshold=-1)['status']=='unresolved')
        check('node cap produces no program',source.compile_seven_degree_cofactor_taylor(graph,support,max_nodes=1)['program'] is None)
        check('source unchanged by compilation',before==source._fingerprint(graph))
        fullgraph=build_reduced_transfer_graph(200)
        full=source.compile_seven_degree_cofactor_taylor(fullgraph,(0,73,198,301,399))
        check('full200 source composes a distant five-row support',full['status']=='ready')
        check('full200 keeps400 rows14 physical800 formal inputs',
              len(full['declaration']['row_outputs'])==400 and len(full['program']['dag'].input_names)==814)
        fullshape=dict(source_nodes=full['source']['node_count'],cofactor_nodes=full['program']['node_count'],
                       formal_inputs=len(full['program']['dag'].input_names),rows=400)
    finally:
        for p in reversed(patches):p.stop()
    paths=('risley_lattice/seven_degree_cofactor_taylor_2026_09_27.py',
        'risley_lattice/seven_degree_coefficients_2026_09_27.py',
        'risley_lattice/cofactor_taylor_2026_09_27.py','risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'paper/SEVEN_DEGREE_COFACTOR_TAYLOR_2026_09_27.md',
        'experiments/seven_degree_cofactor_taylor_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,full200=fullshape,
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
        optical_Taylor_enclosures=0,numerical_optical_path_executed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_cofactor_taylor_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=fullshape)))


if __name__=='__main__':main()
