"""Decision/protocol controls; no fitted or generated optical cases.

Backend replies are mocked only for the full truth table and protocol
corruption checks. The analytic flat-record negative is an actual exact
theorem application and must invoke neither the backend nor an optimizer.
"""
import argparse
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
decision = importlib.import_module('risley_lattice.recoverability')
query_module = importlib.import_module('risley_lattice.recoverability_query')
backend = importlib.import_module('risley_lattice.recoverability_backend')
noise_module = importlib.import_module('risley_lattice.noise_regime')


RECORD = ((F(0), F(0)), (F(1), F(0)))  # Protocol input, never numerically inverted.
TAU = F(1, 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('Refusing to overwrite existing controls')
    checks, scenarios = {}, []

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    def reject(name, function):
        try:
            function()
        except (ValueError, TypeError):
            checks[name] = True
        else:
            raise AssertionError(name + ': rejected input was accepted')

    # The nine complete cases, with the impossible combination fail-closed.
    truth_table = {
        ('sat', 'sat'): 'NOT_RECOVERABLE',
        ('sat', 'unsat'): 'RECOVERABLE',
        ('sat', 'unknown'): 'UNRESOLVED',
        ('unsat', 'sat'): 'EVIDENCE_CONFLICT',
        ('unsat', 'unsat'): 'INCONSISTENT',
        ('unsat', 'unknown'): 'INCONSISTENT',
        ('unknown', 'sat'): 'NOT_RECOVERABLE',
        ('unknown', 'unsat'): 'UNRESOLVED',
        ('unknown', 'unknown'): 'UNRESOLVED',
    }
    for (feasible, pair), expected in truth_table.items():
        actual, _ = decision.classify_evidence(feasible, {'exact': pair})
        check('truth_table_' + feasible + '_' + pair, actual == expected)
    for separator in ('inner', 'outer'):
        for pair in ('sat', 'unsat', 'unknown'):
            for feasible in ('sat', 'unsat', 'unknown'):
                if separator == 'inner' and pair == 'sat':
                    expected = 'EVIDENCE_CONFLICT' if feasible == 'unsat' else 'NOT_RECOVERABLE'
                elif pair == 'sat' and feasible == 'unsat':
                    expected = 'EVIDENCE_CONFLICT'
                elif feasible == 'unsat':
                    expected = 'INCONSISTENT'
                elif separator == 'outer' and pair == 'unsat' and feasible == 'sat':
                    expected = 'RECOVERABLE'
                else:
                    expected = 'UNRESOLVED'
                actual, _ = decision.classify_evidence(feasible, {separator: pair})
                check('rational_direction_' + separator + '_' + pair + '_' + feasible, actual == expected)
    check('conflicting_inner_and_outer_evidence_rejected',
          decision.classify_evidence('sat', {'inner': 'sat', 'outer': 'unsat'})[0] == 'EVIDENCE_CONFLICT')
    check('outer_sat_proves_nonempty_for_exact_unsat',
          decision.classify_evidence('not_run', {'outer': 'sat', 'exact': 'unsat'})[0] == 'RECOVERABLE')
    reject('invalid_truth_table_backend_status', lambda: decision.classify_evidence('sat', {'exact': 'timeout'}))

    def reply(text, names, status):
        value = dict(status=status, input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     exact_arithmetic=True, zero_accuracy=0, validation={'quantifier_count': 0},
                     model={name: dict(kind='rational', numerator=0, denominator=1, smt2='0') for name in names},
                     mock_protocol_evidence=True)
        if status == 'sat':
            value['all_assertions_true_in_model'] = True
        if status == 'unknown':
            value['reason'] = 'mock resource limit; no mathematical inference'
        return value

    def run_protocol(name, replies, expected, *, exact_only=False):
        calls = []
        sequence = iter(replies)

        def mock(text, **kwargs):
            calls.append(kwargs)
            return reply(text, kwargs['model_names'], next(sequence))

        with patch.object(backend, 'solve_smt2', side_effect=mock):
            result = decision.can_recover18(RECORD, eta=0, tolerance=TAU, seconds_per_query=1,
                                           exact_only=exact_only)
        check(name + '_status', result['status'] == expected)
        check(name + '_no_reconstruction', result['numerical_reconstruction_calls'] == 0
              and not result['candidate_input_used'] and not result['local_domain_assumed']
              and result['parameters'] is None and result['original_broad_prior_preserved'])
        check(name + '_bounded_exact_protocol', len(calls) == len(replies)
              and all(row['logic'] == 'QF_NRA' and row['hard_wall_seconds'] == 1 for row in calls))
        check(name + '_honest_unknown', result['status'] != 'UNRESOLVED' or result['can_recover'] is None)
        scenarios.append(dict(name=name, backend_statuses=replies, expected=expected,
                              actual=result['status'], calls=len(calls), mocked=True))
        return result

    # Block all numerical reconstruction and process launches. An accidental
    # fit path must fail the test, even if reported call counters stay zero.
    with ExitStack() as blocked:
        blocked.enter_context(patch('subprocess.Popen', side_effect=AssertionError('Unexpected worker process')))
        for module_name, attribute in (
                ('risley_lattice.recover', 'recover18'),
                ('risley_lattice.solve', 'solve18'),
                ('risley_lattice.decision', '_bounded_worker'),
                ('risley_lattice.ambiguity_search', 'find_actual_ambiguity')):
            module = importlib.import_module(module_name)
            blocked.enter_context(patch.object(module, attribute, side_effect=AssertionError('Unexpected numerical reconstruction')))
        optimizer = importlib.import_module('scipy.optimize')
        for name in ('least_squares', 'minimize', 'differential_evolution'):
            blocked.enter_context(patch.object(optimizer, name, side_effect=AssertionError('Unexpected optimization')))

        with patch.object(backend, 'solve_smt2', side_effect=AssertionError('Analytic negative must not call backend')):
            flat = decision.can_recover18([[0, 0]] * 200, eta=0, tolerance=TAU)
        check('actual_analytic_flat_negative', flat['status'] == 'NOT_RECOVERABLE' and flat['can_recover'] is False)
        check('actual_flat_uses_complete_original_prior', flat['sample_count'] == 200
              and flat['unknown_coordinates'] == 18 and flat['original_broad_prior_preserved'])
        check('actual_flat_has_no_solver_stages_or_fit', not flat['stages'] and flat['numerical_reconstruction_calls'] == 0)
        check('actual_flat_threshold_is_closed_zero', flat['analytic_preflight']['eta_min_exact'] == [0, 1]
              and flat['analytic_preflight']['lower_endpoint_included'])

        # At equality with half the full prior widths, this fixed flat pair
        # does not prove impossibility. No numerical case is generated.
        from risley_lattice.model import LO, HI
        half_widths = [(F.from_float(float(b))-F.from_float(float(a)))/2 for a, b in zip(LO, HI)]
        equal = noise_module.certify_flat_record_regime([[0, 0]], tolerance=half_widths)
        check('actual_twice_target_equality_not_impossible', equal['status'] == 'UNRESOLVED'
              and not any(equal['exceeds_twice_tolerance']))

        run_protocol('outer_unsat_and_feasible', ['unsat', 'sat'], 'RECOVERABLE')
        run_protocol('inner_sat_does_not_wait_for_consistency', ['sat', 'sat'], 'NOT_RECOVERABLE')
        run_protocol('exact_sat_after_inconclusive_cuts', ['unknown', 'unsat', 'sat'], 'NOT_RECOVERABLE')
        run_protocol('pair_safe_but_empty', ['unsat', 'unsat'], 'INCONSISTENT')
        run_protocol('pair_safe_but_consistency_unknown', ['unsat', 'unknown'], 'UNRESOLVED')
        run_protocol('all_pair_queries_unknown_but_inconsistent', ['unknown', 'unknown', 'unknown', 'unsat'], 'INCONSISTENT')
        run_protocol('outer_sat_inner_unsat_do_not_decide', ['sat', 'unsat', 'unknown'], 'UNRESOLVED')
        run_protocol('outer_sat_exact_unsat_needs_no_extra_feasibility', ['sat', 'unsat', 'unsat'], 'RECOVERABLE')
        run_protocol('exact_only_ambiguity', ['sat'], 'NOT_RECOVERABLE', exact_only=True)
        run_protocol('exact_only_safe', ['unsat', 'sat'], 'RECOVERABLE', exact_only=True)
        run_protocol('exact_only_timeout', ['unknown', 'unknown'], 'UNRESOLVED', exact_only=True)

        exact = query_module.build_ambiguity_query(RECORD, eta=F(0), tolerance=TAU, separator='exact')
        check('strict_separation_and_closed_accuracy_metadata', exact['metadata']['pair_separation_strict']
              and not exact['metadata']['native_accuracy_relation_strict']
              and exact['metadata']['pair_separation_tolerances_exact'] == [[1, 500]] * 18)
        authentic = reply(exact['smt2'], exact['model_names'], 'sat')
        check('authentic_exact_sat_protocol_accepted', decision._authenticated_status(exact, authentic) == 'sat')
        for name, mutation in (
                ('stale_query_sat', {'input_sha256': '0' * 64}),
                ('nonexact_sat', {'exact_arithmetic': False}),
                ('nonzero_accuracy_sat', {'zero_accuracy': 1}),
                ('quantified_sat', {'validation': {'quantifier_count': 1}}),
                ('unchecked_sat_model', {'all_assertions_true_in_model': False})):
            altered = dict(authentic, **mutation)
            reject(name + '_rejected', lambda altered=altered: decision._authenticated_status(exact, altered))
        check('unknown_is_not_promoted_by_stale_flags',
              decision._authenticated_status(exact, {'status': 'unknown', 'input_sha256': '0' * 64}) == 'unknown')

        original_builder = query_module.build_ambiguity_query

        def corrupted(name, mutate):
            def builder(*args, **kwargs):
                result = original_builder(*args, **kwargs)
                mutate(result)
                return result
            # Compiler metadata errors must be rejected before trusting a
            # backend answer. The fake UNSAT would otherwise claim success.
            with patch.object(query_module, 'build_ambiguity_query', side_effect=builder), \
                 patch.object(backend, 'solve_smt2', side_effect=lambda text, **kw: reply(text, kw['model_names'], 'unsat')):
                reject(name, lambda: decision.can_recover18(RECORD, eta=0, tolerance=TAU, seconds_per_query=1))

        corrupted('wrong_model_scope_rejected', lambda q: q['metadata'].__setitem__('model', 'coupled_vector'))
        corrupted('narrowed_prior_scope_rejected', lambda q: q['metadata'].__setitem__('full_original_prior', False))
        corrupted('missing_observations_scope_rejected', lambda q: q['metadata'].__setitem__('all_supplied_samples_used_in_every_copy', False))
        corrupted('calibrated_unknowns_rejected', lambda q: q['metadata'].__setitem__('physical_unknowns', 35))
        corrupted('nonstrict_separation_rejected', lambda q: q['metadata'].__setitem__('pair_separation_strict', False))
        corrupted('wrong_separator_direction_rejected', lambda q: q['metadata'].__setitem__('separator', 'inner'))
        corrupted('changed_tolerance_rejected', lambda q: q['metadata'].__setitem__('native_tolerances_exact', [[1, 10]] * 18))
        corrupted('changed_record_binding_rejected', lambda q: q['input_binding']['observations'][0][1].__setitem__(0, [999, 1]))
        corrupted('stale_query_text_hash_rejected', lambda q: q.__setitem__('smt2', q['smt2'] + '; altered query text\n'))

        for name, kwargs in (
                ('negative_eta', dict(eta=-1)), ('boolean_eta', dict(eta=True)),
                ('zero_tolerance', dict(eta=0, tolerance=0)),
                ('invalid_budget', dict(eta=0, seconds_per_query=3601)),
                ('candidate_not_an_input', dict(eta=0, candidate=[0] * 18)),
                ('local_box_not_an_input', dict(eta=0, domain=[0] * 18))):
            reject(name + '_rejected', lambda kwargs=kwargs: decision.can_recover18(RECORD, **kwargs))

    names = ('risley_lattice/recoverability.py', 'risley_lattice/recoverability_query.py',
             'risley_lattice/recoverability_backend.py', 'risley_lattice/noise_regime.py',
             'experiments/recoverability_2026_11_02/check_decision.py')
    report = dict(status='PASS', checks=checks, check_count=len(checks),
        protocol_scenarios=scenarios,
        actual_analytic_control=dict(status=flat['status'], sample_count=flat['sample_count'],
                                     eta=flat['input_binding']['eta_exact'], stages=len(flat['stages'])),
        scope='decision truth table, protocol rejection and exact flat-family theorem; no general optical recovery claim',
        numerical_reconstruction_calls=0, truth_or_generation_helpers_read=False,
        mocked_backend_used_only_for_protocol=True,
        source_hashes={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names})
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    print(json.dumps(dict(status=report['status'], checks=len(checks),
                         actual_flat_status=flat['status'], protocol_scenarios=len(scenarios),
                         output=None if args.output is None else str(args.output)), indent=2))


if __name__ == '__main__':
    main()
