"""Observation-only, full-prior decision BEFORE numerical reconstruction.

For a nonempty compatible set C, an unrestricted native estimate with errors
<= tau exists iff no two members of C differ by > 2*tau in any coordinate.
We ask these existential polynomial questions directly. No fitted candidate,
nominal hardware, local parameter box, or optimization run is an input.

RECOVERABLE means that such an estimate exists, not that an arbitrary feasible
witness is accurate or that a compatible physical estimate has been selected.
Bounded exact-backend calls can still return UNRESOLVED. A resource limit is
never an impossibility result or a promised advance decision.
"""
from fractions import Fraction as F
import argparse
import hashlib
import json
from pathlib import Path
import time

from .noise_regime import (_record, _q, _tolerance, certify_flat_record_regime,
                           regime_applies)


MODEL = 'independent_axis'
GRID = 'ideal_k_over_20'


def _pair(q):
    return [q.numerator, q.denominator]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def classify_evidence(feasibility, ambiguity):
    """Exact truth table after query/input/source evidence is authenticated.

    ambiguity is a mapping from exact/inner/outer to sat/unsat/unknown.
    Inner SAT and outer UNSAT are the only conclusive approximate outcomes.
    """
    allowed = {'sat', 'unsat', 'unknown', 'not_run'}
    if feasibility not in allowed or not set(ambiguity) <= {'exact', 'inner', 'outer'}:
        raise ValueError('Unsupported recoverability evidence')
    if any(status not in allowed for status in ambiguity.values()):
        raise ValueError('Unsupported backend status')
    bad = any(ambiguity.get(k) == 'sat' for k in ('inner', 'exact'))
    good = any(ambiguity.get(k) == 'unsat' for k in ('outer', 'exact'))
    # Every pair query retains both complete optical compatibility formulas.
    # Even outer SAT therefore proves nonemptiness, although its relaxed
    # separation alone does not prove failure of the requested accuracy.
    pair_exists = any(status == 'sat' for status in ambiguity.values())
    if (bad and good) or (pair_exists and feasibility == 'unsat'):
        return 'EVIDENCE_CONFLICT', 'contradictory_exact_decision_evidence'
    if bad:
        return 'NOT_RECOVERABLE', 'two_full_prior_systems_fit_this_record_and_differ_by_more_than_twice_target'
    if feasibility == 'unsat':
        return 'INCONSISTENT', 'no_original_prior_physical_system_fits_the_declared_observation_error'
    if good and (feasibility == 'sat' or pair_exists):
        return 'RECOVERABLE', 'nonempty_compatible_set_has_every_native_coordinate_diameter_at_most_twice_target'
    if good:
        return 'UNRESOLVED', 'diameter_bound_proved_but_nonemptiness_unresolved'
    if feasibility == 'sat' or pair_exists:
        return 'UNRESOLVED', 'compatibility_proved_but_requested_accuracy_unresolved'
    return 'UNRESOLVED', 'no_conclusive_full_prior_decision'


def _authenticated_status(query, reply):
    status = reply.get('status')
    if status not in ('sat', 'unsat'):
        return 'unknown'
    if (reply.get('input_sha256') != query['query_sha256'] or
            reply.get('exact_arithmetic') is not True or reply.get('zero_accuracy') != 0 or
            reply.get('validation', {}).get('quantifier_count') != 0):
        raise ValueError('Conclusive backend reply does not authenticate this exact query')
    if status == 'sat' and reply.get('all_assertions_true_in_model') is not True:
        raise ValueError('SAT model did not satisfy every exact query assertion')
    return status


def _authenticate_query(query, y, noise, tol, kind, separator):
    query_kind = 'feasibility' if kind == 'feasibility' else 'actual_record_ambiguity'
    expected = dict(model=MODEL, grid=GRID, exact_dt=[1,20],
        original_prior_profile='original_binary64', all_supplied_observations_used=True,
        observations=[[k,list(map(_pair,row))] for k,row in enumerate(y)], eta=_pair(noise))
    if kind != 'feasibility':
        expected.update(native_tolerances=list(map(_pair,tol)), separator=separator,
                        threshold_bits=None if separator == 'exact' else 64)
    expected['query_kind'] = query_kind
    if (query['input_binding'] != expected or query['input_sha256'] != _digest(expected) or
            query['query_sha256'] != hashlib.sha256(query['smt2'].encode()).hexdigest()):
        raise ValueError('Query does not bind the exact requested record, error and tolerance')
    meta = query['metadata']
    copies = 1 if kind == 'feasibility' else 2
    if (meta['query_kind'] != query_kind or meta['model'] != MODEL or meta['grid'] != GRID or
            meta['sample_count'] != len(y) or meta['sample_indices'] != list(range(len(y))) or
            meta['full_original_prior'] is not True or
            meta['all_supplied_samples_used_in_every_copy'] is not True or
            meta['same_exact_record_and_eta_in_every_copy'] is not True or
            meta['optical_copies'] != copies or meta['physical_unknowns'] != copies*18 or
            meta['unknowns_per_copy'] != 18 or meta['calibrated_coordinates'] != [] or
            meta['candidate_input_used'] is not False or meta['local_box_used'] is not False or
            meta['sample_subsetting_used'] is not False):
        raise ValueError('Query compiler changed the full-prior decision contract')
    if kind != 'feasibility' and (
            meta['both_copies_use_full_original_prior'] is not True or
            meta['pair_separation_strict'] is not True or meta['native_accuracy_relation_strict'] is not False or
            meta['separator'] != separator or meta['native_separation_exact'] != (separator == 'exact') or
            meta['sat_proves_actual_ambiguity'] != (separator in ('inner','exact')) or
            meta['unsat_proves_no_actual_ambiguity'] != (separator in ('outer','exact')) or
            meta['native_tolerances_exact'] != list(map(_pair,tol)) or
            meta['pair_separation_tolerances_exact'] != [_pair(2*t) for t in tol]):
        raise ValueError('Query compiler changed the native separation or relaxation direction')


def _attach_necessary_cuts(query, prepared, y, noise):
    """Append freshly authenticated data consequences, never supplied priors."""
    cuts = prepared.render(query['physical_mappings'])
    expected = dict(model=MODEL, grid=GRID,
        observations_exact=[list(map(_pair, row)) for row in y],
        eta_exact=_pair(noise), sample_indices=list(range(len(y))))
    if (cuts['input_binding'] != expected or cuts['input_sha256'] != _digest(expected)
            or cuts['physical_mappings'] != query['physical_mappings']):
        raise ValueError('Necessary cuts do not bind this exact observation request')
    if cuts['status'] == 'NOT_APPLICABLE':
        if cuts['assertions'] or cuts['assertion_expressions']:
            raise ValueError('Inapplicable prior cuts must add no constraints')
        return
    if (cuts['status'] != 'APPLIED' or
            cuts['original_full_prior_preserved'] is not True or
            cuts['added_prior_assumptions'] is not False or
            cuts['candidate_or_truth_input_used'] is not False or
            cuts['calibrated_coordinates'] != [] or
            cuts['constraints_are_necessary_data_consequences'] is not True or
            cuts['every_retained_label_projected'] is not True or
            cuts['physical_prism_order_preserved'] is not True or
            cuts['projected_joint_counts_sum'] != cuts['retained_labels_projected'] or
            len(cuts['assertions']) != len(query['physical_mappings']) or
            cuts['assertions'] != ['(assert '+s+')' for s in cuts['assertion_expressions']]):
        raise ValueError('Necessary cuts lost their complete original-prior justification')
    query['metadata']['unstrengthened_query_sha256'] = query['query_sha256']
    query['smt2'] += '\n'.join(cuts['assertions'])+'\n'
    query['query_sha256'] = hashlib.sha256(query['smt2'].encode()).hexdigest()
    query['metadata']['necessary_data_cuts'] = cuts
    query['metadata']['statistics']['assertions'] += len(cuts['assertions'])
    query['source_hashes'].update(cuts['source_hashes'])


def _reduce_query(query):
    """Exact helper elimination under one fixed, bounded structural policy."""
    from .recoverability_circuit import reduce_circuit
    reduced, audit = reduce_circuit(query['smt2'], max_degree=2, max_nodes=32,
                                    preserve_symbols=query['model_names'])
    if (audit['input_sha256'] != query['query_sha256'] or
            audit['output_sha256'] != hashlib.sha256(reduced.encode()).hexdigest() or
            audit['all_original_declared_variables_retained'] is not True or
            audit['every_original_assertion_retained_by_exact_substitution'] is not True or
            audit['same_feasible_set_on_original_declared_variables'] is not True or
            audit['original_prior_and_guards_preserved'] is not True or
            audit['approximation_introduced'] is not False):
        raise ValueError('Circuit reduction failed the exact feasible-set contract')
    query['smt2'] = reduced
    query['query_sha256'] = audit['output_sha256']
    query['metadata']['circuit_reduction'] = audit
    query['metadata']['statistics_scope'] = 'optical graph before exact circuit reduction'
    query['source_hashes'].update(audit['source_hashes'])


def can_recover18(pattern, *, eta, tolerance=F(1, 1000),
                  seconds_per_query=15, memory_mb=1024, exact_only=False,
                  output_directory=None, progress=None):
    """Attempt the full-prior information decision without reconstructing theta.

    All supplied samples are used in every optical copy. Rational cuts can
    discharge the exact decision; otherwise the exact algebraic boundary is
    queried. The fixed policy contains at most three pair queries and one
    feasibility query. It does not search for easier records or narrower priors.
    The per-query wall budget includes backend parsing, solving and extraction;
    compilation and output are measured separately, not silently capped.
    """
    y, noise, tol = _record(pattern), _q(eta, 'eta'), _tolerance(tolerance)
    if noise < 0:
        raise ValueError('eta must be nonnegative')
    if type(seconds_per_query) is not int or not 1 <= seconds_per_query <= 3600:
        raise ValueError('seconds_per_query must be an integer from 1 to 3600')
    if type(memory_mb) is not int or not 64 <= memory_mb <= 8192:
        raise ValueError('memory_mb must be an integer from 64 to 8192')
    if type(exact_only) is not bool:
        raise ValueError('exact_only must be Boolean')
    directory = None if output_directory is None else Path(output_directory)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    binding = dict(model=MODEL, clock=GRID, observations_exact=[list(map(_pair,row)) for row in y],
                   eta_exact=_pair(noise), tolerance_exact=list(map(_pair,tol)))
    result = dict(schema='full_prior_observation_recoverability_decision.v1',
        status='UNRESOLVED', can_recover=None, parameters=None, input_binding=binding,
        input_sha256=_digest(binding), model=MODEL, clock=GRID, unknown_coordinates=18,
        original_broad_prior_preserved=True, every_supplied_sample_used=True,
        sample_count=len(y), decision_before_reconstruction=True,
        candidate_input_used=False, local_domain_assumed=False, truth_input_used=False,
        numerical_reconstruction_calls=0, finite_case_campaign=False,
        estimate_contract='unrestricted native estimate with coordinatewise error <= tolerance',
        compatible_physical_output_decided=False, reconstruction_performed=False,
        parameters_returned=False, independent_unsat_certificate=False,
        proof_trust='Exact polynomial backend is trusted; UNSAT has no separately replayed formal proof.',
        budget=dict(seconds_per_query=seconds_per_query, memory_mb=memory_mb,
                    maximum_backend_calls=2 if exact_only else 4,
                    scope='each backend process; query compilation and output measured separately'),
        stages=[], source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def emit(event):
        if progress is not None:
            progress(event)

    def finish(status, reason):
        result.update(status=status, reason=reason, can_recover=(True if status == 'RECOVERABLE'
                      else False if status == 'NOT_RECOVERABLE' else None),
                      seconds=time.monotonic()-started)
        if directory is not None:
            with (directory/'decision.json').open('x', encoding='utf-8') as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write('\n')
        emit(dict(event='decision', status=status, reason=reason))
        return result

    # A proved exact obstruction may decide the question without invoking an
    # optical solver. Failure of this sufficient shortcut proves nothing.
    flat = certify_flat_record_regime(y, tolerance=tol)
    result['analytic_preflight'] = flat
    if regime_applies(flat, noise):
        return finish('NOT_RECOVERABLE', 'exact_flat_family_proves_actual_record_ambiguity')

    from .recoverability_query import build_ambiguity_query, build_feasibility_query
    from .recoverability_backend import solve_smt2
    from .recoverability_prior_cuts import prepare_necessary_speed_cuts
    emit(dict(event='prepare_data_consequences', sample_count=len(y)))
    cuts_started = time.monotonic()
    prepared_cuts = prepare_necessary_speed_cuts(y, eta=noise)
    result['necessary_data_cuts'] = prepared_cuts.evidence
    result['necessary_data_cuts_seconds'] = time.monotonic()-cuts_started
    feasible, pairs = 'not_run', {}

    def run(kind, separator=None):
        began = time.monotonic()
        emit(dict(event='compile', kind=kind, separator=separator, sample_count=len(y)))
        query = (build_feasibility_query(y, eta=noise) if kind == 'feasibility' else
                 build_ambiguity_query(y, eta=noise, tolerance=tol, separator=separator))
        _authenticate_query(query, y, noise, tol, kind, separator)
        _attach_necessary_cuts(query, prepared_cuts, y, noise)
        _reduce_query(query)
        _authenticate_query(query, y, noise, tol, kind, separator)
        compilation_seconds = time.monotonic()-began
        stem = kind if separator is None else kind+'_'+separator
        if directory is not None:
            (directory/(stem+'.smt2')).write_text(query['smt2'], encoding='utf-8')
            with (directory/(stem+'.query.json')).open('x', encoding='utf-8') as stream:
                json.dump({k:v for k,v in query.items() if k != 'smt2'}, stream, indent=2)
        emit(dict(event='solve', kind=kind, separator=separator, compilation_seconds=compilation_seconds,
                  query_sha256=query['query_sha256'], bytes=len(query['smt2'].encode())))
        reply = solve_smt2(query['smt2'], logic='QF_NRA', model_names=query['model_names'],
            timeout_ms=max(1, int(seconds_per_query*.8*1000)), memory_mb=memory_mb,
            hard_wall_seconds=seconds_per_query, lift=True)
        status = _authenticated_status(query, reply)
        stage = dict(kind=kind, separator=separator, accepted_status=status,
            compilation_seconds=compilation_seconds, query_sha256=query['query_sha256'],
            input_sha256=query['input_sha256'], metadata=query['metadata'],
            source_hashes=query['source_hashes'], backend=reply)
        result['stages'].append(stage)
        if directory is not None:
            with (directory/(stem+'.result.json')).open('x', encoding='utf-8') as stream:
                json.dump(stage, stream, indent=2, allow_nan=False)
        emit(dict(event='stage_finished', kind=kind, separator=separator, status=status,
                  reason=reply.get('reason')))
        return status

    # Outer UNSAT and inner SAT can answer the exact question with rational
    # coefficients. No converse inference is made from either relaxation.
    for separator in (('exact',) if exact_only else ('outer', 'inner', 'exact')):
        pairs[separator] = run('ambiguity', separator)
        status, reason = classify_evidence(feasible, pairs)
        if status in ('RECOVERABLE', 'NOT_RECOVERABLE', 'EVIDENCE_CONFLICT'):
            result['obligations'] = dict(feasibility=feasible, pair_queries=pairs)
            return finish(status, reason)
        if pairs[separator] == 'unsat' and separator in ('outer', 'exact'):
            break
    if any(value == 'sat' for value in pairs.values()):
        # A pair SAT already supplies physical compatibility. Repeating the
        # one-copy existence question cannot improve the remaining obligation.
        feasible = 'sat'
        result['feasibility_source'] = 'authenticated_pair_query_sat'
    else:
        feasible = run('feasibility')
    result['obligations'] = dict(feasibility=feasible, pair_queries=pairs)
    return finish(*classify_evidence(feasible, pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON positions and hard eta; optional native tolerance')
    parser.add_argument('--output', type=Path, required=True, help='New immutable result directory')
    parser.add_argument('--seconds-per-query', type=int, default=15)
    parser.add_argument('--memory-mb', type=int, default=1024)
    parser.add_argument('--exact-only', action='store_true')
    args = parser.parse_args()
    text = args.input.read_text(encoding='utf-8-sig')
    data = json.loads(text)
    if data.get('model', MODEL) != MODEL or data.get('clock', data.get('grid',GRID)) != GRID:
        parser.error('Only independent_axis with ideal_k_over_20 is supported')
    # Measurements retain the declared binary64 input convention. Accuracy
    # literals mean exact native decimal tolerances, avoiding spurious huge
    # algebraic degrees from the binary64 spelling of .001.
    exact_tolerance = json.loads(text, parse_float=F).get('tolerance', F(1,1000))
    can_recover18(data['positions'], eta=data['eta'], tolerance=exact_tolerance,
        seconds_per_query=args.seconds_per_query, memory_mb=args.memory_mb,
        exact_only=args.exact_only, output_directory=args.output,
        progress=lambda event: print(json.dumps(event), flush=True))


if __name__ == '__main__':
    main()
