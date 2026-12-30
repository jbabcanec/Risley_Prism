"""Symbolic optical construction and generic exact acceptance primitives only."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import physical_acceptance_2026_09_27 as acceptance
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import exact_prior
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph, build_reduced_transfer_graph


def main():
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    # Exact scalar algebraic prior comparisons are not a parameter state.
    for name, index in (('speed_step', 0), ('wedge', 3), ('phase_half', 6), ('beam', 14)):
        cap = exact_prior.CAPS[name]
        for sign in (-1, 1):
            check('native '+name+' inner endpoint sign '+str(sign),
                  acceptance.native_coordinate_membership(index, sign*cap.lower))
            check('native '+name+' outer endpoint sign '+str(sign),
                  not acceptance.native_coordinate_membership(index, sign*cap.upper))
        inside = (cap.lower*3+cap.upper)/4
        # Independently compare via the count of all positive roots below r.
        expected = exact_prior.sturm_root_count(cap.polynomial, F(0), inside) < cap.positive_root_index
        check('interior isolator comparison agrees with independent positive root count '+name,
              acceptance.native_coordinate_membership(index, inside) == expected)
    for index in (9, 10, 11):
        check('original binary64 glass endpoints retained '+str(index),
              acceptance.native_coordinate_membership(index, exact_prior.ORIGINAL_GLASS_LO) and
              acceptance.native_coordinate_membership(index, exact_prior.ORIGINAL_GLASS_HI))
        check('nearby exact decimal lower bound is not silently the original glass prior '+str(index),
              not acceptance.native_coordinate_membership(index, F(13, 10)))
    for index, value in ((True, 0), (18, 0), (3, 0.1)):
        try:
            acceptance.native_coordinate_membership(index, value)
        except (ValueError, TypeError):
            check('invalid exact native scalar input rejected '+str((index, value)), True)
        else:
            raise AssertionError('Invalid native scalar accepted')

    for relation, interval, expected in (
        ('eq', (-1, 1), False), ('eq', (0, 1), False), ('eq', (0, 0), True),
        ('ge', (0, 1), True), ('ge', (-1, 1), False),
        ('gt', (0, 1), False), ('gt', (1, 2), True),
        ('ne', (-1, 1), False), ('ne', (-2, -1), True)):
        gate = acceptance.classify_interval_predicates((('test', 'value', relation),), {'value': interval})
        check('generic relation '+relation+' interval '+str(interval),
              gate['all_predicates_proved'] == expected and not gate['physical_existence_proved'])
    b = ar.ExpressionBuilder(); x = b.input('generic_radical')
    original = b.freeze({'unrepaired_root': x.sqrt()})
    check('unclipped generic negative radicand is unresolved',
          ar.evaluate_dag(original, {'generic_radical': -1})['status'] == 'unresolved')
    check('closed generic zero root remains defined',
          ar.evaluate_dag(original, {'generic_radical': 0})['output_intervals']['unrepaired_root'] == (0, 0))
    boundary = acceptance.classify_exit_root_scope(((F(1, 2), 1), (0, 0)))
    check('closed boundary root never proves strict physical transmission',
          boundary['all_closed_exit_roots_proved'] and
          not boundary['all_strict_exit_roots_proved'] and not boundary['physical_existence_proved'])
    strict_roots = acceptance.classify_exit_root_scope(((F(1, 2), 1), (F(1, 3), 1)))
    check('strict-root scope requires positive lower endpoints for every exit',
          strict_roots['all_closed_exit_roots_proved'] and strict_roots['all_strict_exit_roots_proved']
          and not strict_roots['physical_existence_proved'])
    uncertain = acceptance.classify_exit_root_scope(((-F(1, 10), F(1, 10)),))
    check('uncertain exit root supplies neither a closed nor a strict witness',
          not uncertain['all_closed_exit_roots_proved'] and not uncertain['all_strict_exit_roots_proved'])
    b = ar.ExpressionBuilder(); w = b.input('generic_tangent')
    clipped = b.clip(w, -F(4, 5), F(4, 5))
    artificial = b.freeze({'clipped_root': (1-clipped.square()).sqrt(),
                          'original_radicand': 1-w.square()})
    counterfeit_margin = ar.evaluate_dag(artificial, {'generic_tangent': 2})
    check('positive clipped diagnostic cannot establish an original root domain',
          counterfeit_margin['output_intervals']['clipped_root'][0] > 0 and
          counterfeit_margin['output_intervals']['original_radicand'][1] < 0)

    # Free symbolic variables, no assignment of a physical state or optical value.
    Q, V, x, B, E = map(P.variable, range(5))
    R2, L = Q*Q+V*V, Q*x+V*B
    Nu, Nt, D = Q*L-V*E, V*L+Q*E, Q*B-V*x
    check('symbolic raw exit recovers positive normal with correct orientation',
          not (Q*Nt-V*Nu-R2*E).terms)
    check('symbolic raw exit preserves the tangential component',
          not (Q*Nu+V*Nt-R2*L).terms)
    check('symbolic rotated pair has the required squared norm',
          not (Nu*Nu+Nt*Nt-R2*(L*L+E*E)).terms)
    check('symbolic shared energy identity follows from original root equation',
          not (D*D+L*L-R2-R2*(B*B+x*x-1)).terms)
    check('symbolic gain invariant follows from the original exit formulas',
          not (Q*(D-E)-R2*B+Nt).terms)

    forbidden = AssertionError('Optical numerical construction/evaluation is forbidden')
    with patch.object(acceptance, 'enclose_physical_acceptance', side_effect=forbidden), \
         patch.object(acceptance, 'evaluate_dag', side_effect=forbidden), \
         patch.object(ar, 'evaluate_dag', side_effect=forbidden), \
         patch.object(extension, 'evaluate_dag', side_effect=forbidden), \
         patch.object(extension, 'enclose_extension_coefficients', side_effect=forbidden), \
         patch.object(ReducedTransferGraph, 'evaluate', side_effect=forbidden), \
         patch.object(ReducedTransferGraph, 'witness_from_theta', side_effect=forbidden), \
         patch.object(P, 'evaluate', side_effect=forbidden):
        graph = build_reduced_transfer_graph(2)
        before = acceptance._fingerprint(graph)
        program = acceptance.compile_physical_acceptance(graph)
        check('actual optical acceptance program compiles symbolically', program['status'] == 'ready')
        d = program['declaration']
        check('original physics has no min/max repair or denominator clamp',
              all(node.op not in ('minimum', 'maximum') for node in program['dag'].nodes)
              and d['original_physics_unclipped'] and not d['clipped_diagnostics_used_for_acceptance'])
        check('all18 physical inputs and full native prior remain explicit',
              len(d['physical_input_names']) == 18 and len(d['native_prior']['coordinates']) == 18)
        check('targets and allowances remain formal uninstantiated inputs',
              len(program['dag'].input_names) == 18+2*4 and d['optical_records_instantiated'] == 0)
        check('every original branch is represented and closed critical roots retained',
              len(d['branch_bindings']) == 12 and
              all(relation == 'ge' for label, output, relation in d['predicates']
                  if label.endswith(':original_exit_radicand')))
        check('every original forward direction is strictly proved',
              sum(relation == 'gt' for label, output, relation in d['predicates']
                  if label.endswith(':original_forward')) == 12)
        check('canonical identities have explicit reconstructed semantic coverage',
              d['canonical_equations_proved_by_operation_semantics'] == tuple(c.label for c in graph.equalities))
        check('source program replays against actual caller graph',
              acceptance.verify_physical_acceptance_program(graph, program))
        check('compilation proves no physical point or fit', program['physical_existence_proved'] is False)
        sparse = acceptance.compile_physical_acceptance(graph, row_keys=((1, 0),), data_radius=50,
                                                       profile_threshold=F(1, 8))
        sd = sparse['declaration']
        check('sparse accepted data scope cannot imply a full declared record',
              sparse['status'] == 'ready' and not sd['all_declared_rows_selected'])
        check('data mode gates original roots only at selected output rows',
              sum(binding['original_data_margin'] is not None for binding in sd['branch_bindings']) == 3)
        check('mode and threshold remain caller-bound',
              acceptance.verify_physical_acceptance_program(graph, sparse, row_keys=((1, 0),),
                  data_radius=50, profile_threshold=F(1, 8)) and
              not acceptance.verify_physical_acceptance_program(graph, sparse, row_keys=((1, 0),)))
        strict = acceptance.compile_physical_acceptance(graph, strict_transmission=True)
        check('strict transmission is explicit and separately rebound',
              all(relation == 'gt' for label, output, relation in strict['declaration']['predicates']
                  if label.endswith(':original_exit_radicand')) and
              not acceptance.verify_physical_acceptance_program(graph, strict))
        augmented = deepcopy(graph)
        auxiliary = augmented._variable('arbitrary_source_auxiliary')
        augmented._bound(auxiliary, -1, 1)
        augmented.equalities.append(Constraint('extra:exact_zero_required', auxiliary-P.variable(3), 'eq'))
        augmented.inequalities.append(Constraint('extra:strict_guard', auxiliary+1, 'gt'))
        augmented.rational_bounds[12] = (F(51), F(199))
        extra = acceptance.compile_physical_acceptance(augmented)
        ed = extra['declaration']
        check('additional lifted source variable needs an explicit witness input',
              extra['status'] == 'ready' and len(ed['auxiliary_bindings']) == 1)
        check('added equality has an exact-zero predicate rather than an inferred existence flag',
              ed['added_equalities_require_exact_zero'] == ('extra:exact_zero_required',) and
              ('source_equality:extra:exact_zero_required',
               'accept:source_equality:extra:exact_zero_required', 'eq') in ed['predicates'])
        check('narrowed affine source range survives as a mandatory bound',
              ed['source_cell'][12] == (F(51), F(199)))
        check('source extension cannot inherit the old unrestricted program',
              not acceptance.verify_physical_acceptance_program(augmented, program))
        for kind in ('equation', 'prior', 'output'):
            changed = deepcopy(graph)
            if kind == 'equation': changed.equalities.pop(0)
            elif kind == 'prior': changed.priors.pop()
            else: changed.output_indices[0].reverse()
            check('changed actual source is rejected '+kind,
                  acceptance.compile_physical_acceptance(changed)['status'] == 'unresolved')
        forged = deepcopy(program)
        forged['declaration']['added_equalities_require_exact_zero'] = ('unearned',)
        check('forged proof scope fails reconstruction',
              not acceptance.verify_physical_acceptance_program(graph, forged))
        check('node budget exhaustion is unresolved',
              acceptance.compile_physical_acceptance(graph, max_nodes=0)['status'] == 'unresolved')
        check('actual source graph stays unchanged', acceptance._fingerprint(graph) == before)
        large = acceptance.compile_physical_acceptance(build_reduced_transfer_graph(200))
        check('full200 source-only program binds all400 original output rows',
              large['status'] == 'ready' and len(large['declaration']['row_bindings']) == 400 and
              large['declaration']['all_declared_rows_selected'] and
              len(large['dag'].input_names) == 818)
        full_node_count = large['node_count']

    paths = ('risley_lattice/physical_acceptance_2026_09_27.py',
        'risley_lattice/exact_prior.py', 'risley_lattice/reduced_transfer_graph.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/PHYSICAL_ACCEPTANCE_2026_09_27.md',
        'experiments/physical_acceptance_control_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        full200_symbolic_node_count=full_node_count, full200_formal_input_count=818,
        optical_states=0, optical_records=0, optical_evaluations=0,
        optical_forward_calls=0, optical_contractions=0, numerical_acceptance_path_executed=False,
        physical_fit_demonstrated=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path = ROOT/'experiments/results/universal_attack_2026_09_27/physical_acceptance_control.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'physical acceptance source/primitive controls;', full_node_count, 'symbolic nodes')


if __name__ == '__main__': main()
