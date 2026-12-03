"""Actual optical source compilation only; every numerical evaluator forbidden."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.center_expression_arithmetic_2026_09_27 import ExpressionDAG,Node,dag_fingerprint
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as compiler


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    forbidden=AssertionError('Optical expression/state/record evaluation is not authorized in this control')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden),\
         patch.object(P,'evaluate',side_effect=forbidden),\
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden),\
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden),\
         patch.object(compiler,'evaluate_dag',side_effect=forbidden),\
         patch.object(compiler,'verify_evaluation',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2);before=compiler._fingerprint(graph)
        program=compiler.compile_center_extension(graph)
        check('actual source compiles',program['status']=='ready')
        check('source untouched by compiler',compiler._fingerprint(graph)==before)
        check('source replay succeeds',compiler.verify_center_extension(graph,program))
        d=program['declaration'];dag=program['dag']
        check('fourteen named nonlinear coordinates retained',dag.input_names==compiler.INPUT_NAMES and len(d['nonlinear_indices'])==14)
        check('allfour affine variables stay in fullnativebox',d['affine_indices']==(12,13,16,17) and d['affine_bounds']==compiler.NATIVE_AFFINE_BOX)
        check('caller default is samplemajor allrows',d['row_keys']==((0,0),(0,1),(1,0),(1,1)))
        check('exact grid retained',d['rational_sample_step']==F(1,20))
        check('native binary glass retained',d['input_bounds'][9]==(F(1.3),F(1.8)) and F(1.8)!=F(9,5))
        check('no numerical physical existence claim',program['physical_existence_proved'] is False and program['optical_expression_evaluations']==0)
        outputs=dict(dag.outputs)
        for axis in range(2):
            cross=dag.nodes[outputs[f'A_0_{axis}_{3-axis}']]
            check('opposite source coefficient is exact zero axis'+str(axis),cross.op=='constant' and cross.value==0)
        data=compiler.compile_center_extension(graph,data_radius=50)
        check('data extension compiles without a record',data['status']=='ready')
        check('data mode requires caller binding',not compiler.verify_center_extension(graph,data))
        check('caller-bound data mode replays',compiler.verify_center_extension(graph,data,data_radius=50))
        check('data cap remains a premise',data['declaration']['data_cap_verified'] is False)
        check('positive later data margins and critical universal zeros differ',
            d['required_normalized_root_margins']==(0,0,0) and min(data['declaration']['required_normalized_root_margins'][1:])>0)
        sparse=compiler.compile_center_extension(graph,row_keys=((1,1),))
        check('sparse rows require actual caller mapping',not compiler.verify_center_extension(graph,sparse) and
            compiler.verify_center_extension(graph,sparse,row_keys=((1,1),)))
        local=deepcopy(graph);local.rational_bounds[9]=(F(7,5),F(8,5));local.rational_bounds[12]=(F(100),F(110))
        narrowed=compiler.compile_center_extension(local)
        check('localq domain retained while fullnativeaffinefiber retained',narrowed['declaration']['input_bounds'][9]==(F(7,5),F(8,5)) and
            narrowed['declaration']['affine_bounds']==compiler.NATIVE_AFFINE_BOX and
            narrowed['declaration']['source_affine_bounds'][0]==(100,110))
        check('source-specific program cannot attach to broader source',not compiler.verify_center_extension(graph,narrowed))
        limited=compiler.compile_center_extension(graph,max_nodes=1)
        check('symbolic node cap returns no program',limited['status']=='unresolved' and limited['dag'] is None)
        for label,args in (('emptyrows',dict(row_keys=())),('duplicaterows',dict(row_keys=((0,0),(0,0)))),
                           ('badrow',dict(row_keys=((2,0),))),('badcap',dict(data_radius=compiler.SECOND_THRESHOLD))):
            result=compiler.compile_center_extension(graph,**args)
            check('invalid compilation request rejected '+label,result['status']=='unresolved' and result['dag'] is None)
        changed=deepcopy(graph);changed.equalities.pop()
        check('missing source equality rejected',compiler.compile_center_extension(changed)['status']=='unresolved')
        changed=deepcopy(graph);changed.inequalities.pop()
        check('missing source branch guard rejected',compiler.compile_center_extension(changed)['status']=='unresolved')
        changed=deepcopy(graph);changed.output_indices[1].reverse()
        check('altered output mapping rejected',compiler.compile_center_extension(changed)['status']=='unresolved')
        forged=deepcopy(program);nodes=list(dag.nodes);j=outputs['beta_0_0'];nodes[j]=Node('constant',(),F(0))
        forged['dag']=ExpressionDAG(tuple(nodes),dag.input_names,dag.outputs)
        forged['declaration']['dag_fingerprint']=dag_fingerprint(forged['dag']);forged['fingerprint']=compiler._digest(forged['declaration'])
        check('self-hashed changed coefficient program rejected',not compiler.verify_center_extension(graph,forged))
        ext=deepcopy(graph);ext.inequalities.append(Constraint('source:extra',P.variable(16),'ge'))
        extra=compiler.compile_center_extension(ext)
        check('extra source obligations kept without an uppermembershipclaim',extra['status']=='ready' and
            extra['declaration']['source_extra_constraints_not_certified_by_profile_upper'] is True and
            not compiler.verify_center_extension(ext,program))
        full_graph=build_reduced_transfer_graph(200)
        full=compiler.compile_center_extension(full_graph)
        check('full200source compiles all400 rows',full['status']=='ready' and len(full['declaration']['row_bindings'])==400)
        check('full200 actual output indices bound',all(b['actual_output_index']==full_graph.output_indices[b['sample']][b['axis']] for b in full['declaration']['row_bindings']))
        names=dict(full['dag'].outputs)
        check('full200 coefficientanddiagnostic outputs complete',len(names)==8000 and len(full['declaration']['diagnostic_bindings'])==1200)
        check('allphysicalparameters retained in full200',full['declaration']['all18_parameters_retained'] and
            len(full['dag'].input_names)+len(full['declaration']['affine_indices'])==18)
        check('full200 program has no trig or runtime optical operation',all(node.op in
            ('input','constant','add','neg','mul','square','reciprocal','sqrt','minimum','maximum') for node in full['dag'].nodes))
    paths=('risley_lattice/center_extension_compiler_2026_09_27.py',
        'paper/CENTER_EXTENSION_COMPILER_2026_09_27.md',
        'experiments/center_extension_compiler_control_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py',
        'paper/CENTER_EXTENSION_SOURCE_SPEC_2026_09_27.md',
        'paper/PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md',
        'paper/PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        full200_expression_nodes=full['node_count'],full200_coefficient_rows=400,
        full200_named_outputs=8000,full200_diagnostic_stages=1200,
        optical_expression_evaluations=0,optical_record_evaluations=0,
        physical_state_evaluations=0,optical_forward_calls=0,optical_contractor_visits=0,
        physical_existence_proved=False,full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/center_extension_compiler_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200_expression_nodes=full['node_count'],report=str(path))))


if __name__=='__main__':main()
