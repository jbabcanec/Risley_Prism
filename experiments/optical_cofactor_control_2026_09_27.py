"""Compile actual optical cofactor sources without data or optical evaluation."""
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
from risley_lattice import cofactor_expression_2026_09_27 as cofactor
from risley_lattice import optical_cofactor_2026_09_27 as optical


def main():
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    forbidden = AssertionError('No optical expression, record or state evaluation authorized')
    with patch.object(ReducedTransferGraph, 'evaluate', side_effect=forbidden), \
         patch.object(ReducedTransferGraph, 'witness_from_theta', side_effect=forbidden), \
         patch.object(ReducedTransferGraph, 'observation_constraints', side_effect=forbidden), \
         patch.object(Polynomial, 'evaluate', side_effect=forbidden), \
         patch.object(arithmetic, 'evaluate_dag', side_effect=forbidden), \
         patch.object(arithmetic, 'verify_evaluation', side_effect=forbidden), \
         patch.object(extension, 'evaluate_dag', side_effect=forbidden), \
         patch.object(extension, 'verify_evaluation', side_effect=forbidden), \
         patch.object(optical, 'evaluate_dag', side_effect=forbidden):
        graph = build_reduced_transfer_graph(3)
        before = optical._fingerprint(graph)
        support = (0, 1, 2, 3, 4)
        program = optical.compile_optical_cofactor(graph, support)
        check('actual source compiles with formal observations', program['status'] == 'ready')
        d, c = program['declaration'], program['program']
        check('actual source replay succeeds', optical.verify_optical_cofactor(graph, program, support))
        check('all14 nonlinear plus4 native affine unknowns retained',
              len(d['input_names']) == 14 and d['affine_bounds'] == extension.NATIVE_AFFINE_BOX)
        check('formal data have no instantiated values', c['context']['formal_data'] and
              c['context']['targets'] is None and c['context']['allowances'] is None)
        check('formal input names bind all six declared optical rows',
              c['context']['formal_target_inputs'] == d['formal_target_names'] and
              c['context']['formal_allowance_inputs'] == d['formal_allowance_names'] and
              len(d['formal_target_names']) == 6)
        check('actual optical source prefix retained unchanged',
              c['dag'].nodes[:len(program['source']['dag'].nodes)] == program['source']['dag'].nodes)
        check('native identity prior rows appended in coordinate order',
              tuple(b['affine_coordinate'] for b in d['augmented_row_bindings'][6:]) == (0, 1, 2, 3))
        check('source output indices bound to selected support',
              all(b['actual_output_index'] == graph.output_indices[b['row_key'][0]][b['row_key'][1]]
                  for b in d['support_bindings']))
        beam_atoms = {i for i, n in enumerate(program['source']['dag'].nodes)
                      if n.op == 'input' and n.value in ('b_x', 'b_y')}
        check('both direct incident-beam terms cancel for five optical rows',
              not any(beam_atoms.intersection(mon) for mon, coefficient in c['polynomials']['center']))
        native_support = (0, 6, 7, 8, 9)
        prior = optical.compile_optical_cofactor(graph, native_support, profile_threshold=F(1, 10))
        check('one optical row and allfour native priors compile', prior['status'] == 'ready')
        radii = prior['program']['polynomials']['radii']
        check('threshold does not widen native priors',
              tuple(r[0][1] for r in radii[1:]) == (75, F(13, 2), 5, 5))
        check('direct beam contribution survives when source prior is present',
              any(beam_atoms.intersection(mon) for mon, coefficient in prior['program']['polynomials']['center']))
        check('changed threshold cannot reuse source proof',
              not optical.verify_optical_cofactor(graph, prior, native_support))
        check('correct threshold replays source proof', optical.verify_optical_cofactor(
              graph, prior, native_support, profile_threshold=F(1, 10)))
        check('changed ordered support cannot reuse proof',
              not optical.verify_optical_cofactor(graph, program, (1, 0, 2, 3, 4)))
        rows = ((2, 1),)
        sparse = optical.compile_optical_cofactor(graph, (0, 1, 2, 3, 4), row_keys=rows)
        check('sparse source binds prior-row offset to actual row count',
              sparse['declaration']['support_bindings'][1]['kind'] == 'native_prior')
        check('sparse caller row mapping replays', optical.verify_optical_cofactor(
              graph, sparse, (0, 1, 2, 3, 4), row_keys=rows))
        check('sparse mapping cannot be silently defaulted',
              not optical.verify_optical_cofactor(graph, sparse, (0, 1, 2, 3, 4)))
        data = optical.compile_optical_cofactor(graph, support, data_radius=50)
        check('data mode compiles without a record or checked amplitude',
              data['status'] == 'ready' and data['declaration']['data_cap_verified'] is False and
              data['optical_records_instantiated'] == 0)
        check('data mode is caller bound', not optical.verify_optical_cofactor(graph, data, support)
              and optical.verify_optical_cofactor(graph, data, support, data_radius=50))
        local = deepcopy(graph)
        local.rational_bounds[9] = (F(7, 5), F(8, 5))
        local.rational_bounds[12] = (F(100), F(110))
        narrow = optical.compile_optical_cofactor(local, support)
        check('narrow source retains q-domain and full affine outer fiber',
              narrow['declaration']['input_bounds'][9] == (F(7, 5), F(8, 5)) and
              narrow['declaration']['affine_bounds'] == extension.NATIVE_AFFINE_BOX)
        check('local source proof cannot attach to broader source',
              not optical.verify_optical_cofactor(graph, narrow, support))
        for label, kwargs in (('node', dict(max_nodes=1)), ('work', dict(max_polynomial_operations=0))):
            result = optical.compile_optical_cofactor(graph, support, **kwargs)
            check(label + ' cap supplies no usable program',
                  result['status'] == 'unresolved' and result['program'] is None)
        for label, bad_support in (('duplicate', (0, 0, 1, 2, 3)), ('short', (0, 1, 2, 3)),
                                   ('outofrange', (0, 1, 2, 3, 10)), ('Boolean', (True, 2, 3, 4, 5))):
            result = optical.compile_optical_cofactor(graph, bad_support)
            check('malformed support rejected ' + label, result['status'] == 'unresolved')
        for label in ('equality', 'guard', 'output'):
            changed = deepcopy(graph)
            if label == 'equality': changed.equalities.pop()
            elif label == 'guard': changed.inequalities.pop()
            else: changed.output_indices[1].reverse()
            check('source mutation rejected ' + label,
                  optical.compile_optical_cofactor(changed, support)['status'] == 'unresolved')
        forged = deepcopy(program)
        forged['declaration']['physical_existence_proved'] = True
        forged['fingerprint'] = optical._digest(forged['declaration'])
        check('self-hashed existence claim rejected', not optical.verify_optical_cofactor(graph, forged, support))
        forged = deepcopy(program)
        forged['program']['polynomials']['center'] = ()
        check('changed cofactor polynomial rejected', not optical.verify_optical_cofactor(graph, forged, support))
        moving = deepcopy(graph)
        original_compile = optical.compile_cofactor_program
        def mutate_during_compile(*args, **kwargs):
            result = original_compile(*args, **kwargs)
            moving.inequalities.append(Constraint('late:source', Polynomial.variable(16), 'ge'))
            return result
        with patch.object(optical, 'compile_cofactor_program', side_effect=mutate_during_compile):
            check('source mutation during compilation is rejected',
                  optical.compile_optical_cofactor(moving, support)['status'] == 'unresolved')
        check('all source operations leave original graph unchanged', optical._fingerprint(graph) == before)
        check('no physical/native membership or circuit completeness claim',
              not d['physical_existence_proved'] and not d['native_angular_membership_proved'] and
              not d['selected_support_completeness_claimed'])
        full_graph = build_reduced_transfer_graph(200)
        full = optical.compile_optical_cofactor(full_graph, (0, 1, 198, 199, 398))
        check('full200 source with distant rows compiles', full['status'] == 'ready')
        check('full200 program retains all400 formal target allowance pairs',
              len(full['declaration']['formal_target_names']) == 400 and
              len(full['program']['dag'].input_names) == 814)
        check('full200 entire coefficient source remains unmodified prefix',
              full['program']['dag'].nodes[:94750] == full['source']['dag'].nodes)
    # A generic two-band data contract, unrelated to any optical source.
    abstract = optical._record_context((-2, 3), (F(1, 4), F(1, 2)), 2, F(18, 5), F(1, 10))
    check('abstract amplitude cap includes threshold exactly once',
          abstract['effective_row_tolerances'] == (F(7, 20), F(3, 5)) and
          abstract['required_compatible_output_cap'] == F(18, 5))
    try:
        optical._record_context((-2, 3), (F(1, 4), F(1, 2)), 2, F(18, 5), F(1, 5))
    except ValueError:
        check('later threshold requires a new data cap', True)
    else:
        raise AssertionError('Later threshold escaped cap binding')
    paths = ('risley_lattice/optical_cofactor_2026_09_27.py',
             'risley_lattice/cofactor_expression_2026_09_27.py',
             'risley_lattice/center_extension_compiler_2026_09_27.py',
             'risley_lattice/center_expression_arithmetic_2026_09_27.py',
             'paper/OPTICAL_COFACTOR_COMPILER_2026_09_27.md',
             'paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md',
             'experiments/optical_cofactor_control_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        full200_source_nodes=len(full['source']['dag'].nodes),
        full200_cofactor_nodes=full['program']['node_count'], full200_formal_rows=400,
        full200_formal_input_count=len(full['program']['dag'].input_names),
        full200_center_terms=len(full['program']['polynomials']['center']),
        full200_source_atom_fallbacks=full['program']['source_atom_fallbacks'],
        optical_records_instantiated=0, optical_expression_evaluations=0,
        physical_state_evaluations=0, optical_forward_calls=0, optical_contractor_visits=0,
        physical_existence_proved=False, full18_recovery_claimed=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/universal_attack_2026_09_27/optical_cofactor_control.json'
    output.write_text(json.dumps(report, indent=2, default=str) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', checks=len(checks),
                         full200_cofactor_nodes=report['full200_cofactor_nodes'], output=str(output))))


if __name__ == '__main__':
    main()
