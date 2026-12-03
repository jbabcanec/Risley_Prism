"""Source-only cover binding controls; no optical data context is instantiated."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import profiled_cover_2026_09_27 as driver
from risley_lattice import profiled_cover_source_2026_09_27 as source


def main():
    checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)
    forbidden = AssertionError('No optical record, arithmetic or cover execution authorized')
    with patch.object(ReducedTransferGraph, 'evaluate', side_effect=forbidden), \
         patch.object(ReducedTransferGraph, 'witness_from_theta', side_effect=forbidden), \
         patch.object(ReducedTransferGraph, 'observation_constraints', side_effect=forbidden), \
         patch.object(Polynomial, 'evaluate', side_effect=forbidden), \
         patch.object(arithmetic, 'evaluate_dag', side_effect=forbidden), \
         patch.object(arithmetic, 'verify_evaluation', side_effect=forbidden), \
         patch.object(extension, 'evaluate_dag', side_effect=forbidden), \
         patch.object(extension, 'verify_evaluation', side_effect=forbidden), \
         patch.object(driver, 'start_cover', side_effect=forbidden), \
         patch.object(driver, 'advance_cover', side_effect=forbidden), \
         patch.object(driver, 'verify_cover', side_effect=forbidden), \
         patch.object(source, '_record_context', side_effect=forbidden):
        graph = build_reduced_transfer_graph(2)
        before = source._fingerprint(graph)
        spec = source.compile_profiled_cover_source(graph)
        d = spec['declaration']
        check('actual source specification compiles', spec['status'] == 'ready')
        check('actual source specification replays', source.verify_profiled_cover_source(graph, spec))
        check('all14 nonlinear and4 affine coordinates retained',
              len(d['input_names']) == 14 and len(d['affine_indices']) == 4 and
              d['affine_bounds'] == extension.NATIVE_AFFINE_BOX)
        check('source priors and exact sampling retained',
              d['input_bounds'][9] == (F(1.3), F(1.8)) and d['rational_sample_step'] == F(1, 20))
        check('rows bind actual sample/axis output indices',
              all(b['actual_output_index'] == graph.output_indices[b['sample']][b['axis']]
                  for b in d['row_bindings']))
        check('named rows point at actual DAG outputs',
              all(name in dict(spec['source']['dag'].outputs) for beta, A in d['row_outputs']
                  for name in (beta,)+A))
        check('no data or numerical cover instantiated',
              not d['targets_instantiated'] and not d['optical_numerical_cover_executed'] and
              spec['optical_records_instantiated'] == 0)
        check('no physical or native-membership conclusion',
              not d['physical_existence_proved'] and not d['native_angular_membership_proved'])
        check('termination statement keeps separate physical domain obligation',
              'physical-domain classification remains separate' in d['positive_gap_termination_scope'])
        data = source.compile_profiled_cover_source(graph, data_radius=50, profile_threshold=F(1, 10))
        check('data extension retains unverified cap premise', data['status'] == 'ready' and
              not data['declaration']['data_cap_verified'])
        check('data mode and threshold require caller binding',
              not source.verify_profiled_cover_source(graph, data) and
              source.verify_profiled_cover_source(graph, data, data_radius=50, profile_threshold=F(1, 10)))
        sparse = source.compile_profiled_cover_source(graph, row_keys=((1, 1),))
        check('sparse row context replays only with actual selection',
              not source.verify_profiled_cover_source(graph, sparse) and
              source.verify_profiled_cover_source(graph, sparse, row_keys=((1, 1),)))
        local = deepcopy(graph)
        local.rational_bounds[9] = (F(7, 5), F(8, 5))
        local.rational_bounds[12] = (F(100), F(110))
        narrow = source.compile_profiled_cover_source(local)
        check('narrow source cell preserves full native affine outer box',
              narrow['declaration']['input_bounds'][9] == (F(7, 5), F(8, 5)) and
              narrow['declaration']['source_affine_bounds'][0] == (100, 110) and
              narrow['declaration']['affine_bounds'] == extension.NATIVE_AFFINE_BOX)
        check('restricted source specification cannot attach to broader graph',
              not source.verify_profiled_cover_source(graph, narrow))
        added = deepcopy(graph)
        added.inequalities.append(Constraint('extra:source', Polynomial.variable(16), 'ge'))
        extra = source.compile_profiled_cover_source(added)
        check('extra source restriction retained without accepting upper witness',
              extra['status'] == 'ready' and extra['declaration']['source_restrictions_not_certified_by_formula_upper'])
        check('extra source changes specification identity', not source.verify_profiled_cover_source(added, spec))
        for label, mutate in (
            ('equality', lambda g: g.equalities.pop()),
            ('guard', lambda g: g.inequalities.pop()),
            ('output', lambda g: g.output_indices[1].reverse()),
        ):
            changed = deepcopy(graph); mutate(changed)
            check('mutated source rejected ' + label,
                  source.compile_profiled_cover_source(changed)['status'] == 'unresolved')
        for label, kwargs in (
            ('negative threshold', dict(profile_threshold=-1)),
            ('data endpoint', dict(data_radius=extension.SECOND_THRESHOLD)),
            ('node cap', dict(max_nodes=1)),
            ('duplicate rows', dict(row_keys=((0, 0), (0, 0)))),
        ):
            result = source.compile_profiled_cover_source(graph, **kwargs)
            check(label+' returns no usable source', result['status'] == 'unresolved' and result['source'] is None)
        for field, value in (('physical_existence_proved', True), ('affine_bounds', ((100, 100),)*4),
                             ('row_outputs', ())):
            forged = deepcopy(spec)
            forged['declaration'][field] = value
            forged['fingerprint'] = source._digest(forged['declaration'])
            check('self-hashed declaration forgery rejected '+field,
                  not source.verify_profiled_cover_source(graph, forged))
        check('source remains unchanged', source._fingerprint(graph) == before)
        full_graph = build_reduced_transfer_graph(200)
        full = source.compile_profiled_cover_source(full_graph)
        check('full200 source compiles all400 profile rows',
              full['status'] == 'ready' and len(full['declaration']['row_outputs']) == 400)
        check('full200 DAG keeps only14 nonlinear inputs',
              len(full['source']['dag'].input_names) == 14 and full['source']['node_count'] == 94750)
    paths = ('risley_lattice/profiled_cover_source_2026_09_27.py',
        'risley_lattice/profiled_cover_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/optical_cofactor_2026_09_27.py',
        'paper/PROFILED_COVER_SOURCE_2026_09_27.md',
        'experiments/profiled_cover_source_control_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        full200_source_nodes=94750, full200_profile_rows=400,
        nonlinear_inputs=14, affine_unknowns=4,
        optical_records_instantiated=0, optical_cover_starts=0,
        optical_cover_advances=0, optical_expression_evaluations=0,
        physical_existence_proved=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path = ROOT/'experiments/results/universal_attack_2026_09_27/profiled_cover_source_control.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', checks=len(checks), output=str(path))))


if __name__ == '__main__': main()
