"""Exact recoverability-query composition and boundary controls; no case search."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from fractions import Fraction as F
from unittest.mock import patch
import argparse
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice import recoverability_query as query
from risley_lattice import exact_native_accuracy as native
from risley_lattice import exact_real_backend as backend
from risley_lattice.exact_prior import export_prior


def _reject(call):
    try:
        call()
    except (TypeError, ValueError):
        return
    raise AssertionError('Invalid exact query input accepted')


def _parse(compiled, z3):
    declarations = backend._commands(compiled['smt2'], 'QF_NRA')
    assert all(declarations[name] == 'Real' for name in compiled['model_names'])
    ast = z3.parse_smt2_string(compiled['smt2'])
    return backend._validate_polynomial_formula(z3, ast, quantified=False)


def _predicate(index, tolerance, separator, boundary):
    prior = export_prior()
    left = {r['transformed_name']: 'L_'+r['transformed_name'] for r in prior['coordinates']}
    right = {r['transformed_name']: 'R_'+r['transformed_name'] for r in prior['coordinates']}
    tolerances = [F(1000)]*18; tolerances[index] = tolerance
    relation = native.accuracy_relation(prior, [2*t for t in tolerances], left, right,
                                        strict=False, prefix='boundary')
    relation = query._separator_relation(relation, separator, 64)
    name = prior['coordinates'][index]['transformed_name']
    x, z = left[name], right[name]
    lines = ['(set-logic QF_NRA)', f'(declare-fun {x} () Real)', f'(declare-fun {z} () Real)']
    lines += [f'(declare-fun {name} () Real)' for name in relation['declarations']]
    lines += [f'(assert {condition})' for condition in relation['assertions']]
    if index == 12:
        # Both native distances are inside [50,200]. At 51 the separation
        # is exactly 2*tau=1; 51.001 exceeds it strictly.
        lines += [f'(assert (= {x} 50))',
                  f'(assert (= {z} {"51" if boundary else "(/ 51001 1000)"}))']
    else:
        # Beam angles are +/-22.5 degrees: r=tan(pi/8)=sqrt(2)-1.
        # Their difference is exactly 45=2*tau, and tan(45 degrees)=1.
        # The perturbed right angle remains strictly within the +/-25 prior.
        lines += ['(declare-fun r () Real)', '(assert (= (+ (* r r) (* 2 r)) 1))',
                  '(assert (> r (/ 2 5)))', '(assert (< r (/ 21 50)))',
                  f'(assert (= {x} (- r)))',
                  f'(assert (= {z} {"r" if boundary else "(+ r (/ 1 1000))"}))']
    lines.append('(assert (not '+relation['expression']+'))')
    return '\n'.join(lines)+'\n'


def checks():
    started = time.monotonic(); groups = []
    observations = ((F(1, 3), F(-2, 7)), (F(5, 11), F(13, 17)), (F(-19, 23), F(29, 31)))
    indices = (0, 1, 7); eta = F(1, 10**8)
    z3 = backend._load_z3()
    # Parsing and composition are allowed here; no full optical model is solved.
    with patch.object(backend, 'solve_smt2', side_effect=AssertionError('Unexpected optical solve during compilation')):
        feasible = query.build_feasibility_query(observations, eta=eta, sample_indices=indices)
        copies = {mode: query.build_ambiguity_query(observations, eta=eta, sample_indices=indices,
                                                   separator=mode) for mode in ('exact', 'outer', 'inner')}
        compiled = [feasible, *copies.values()]
        parsing = [_parse(q, z3) for q in compiled]
    assert feasible['metadata']['physical_unknowns'] == 18
    for mode, q in copies.items():
        meta = q['metadata']
        assert meta['physical_unknowns'] == 36 and meta['unknowns_per_copy'] == 18
        assert len(q['model_names']) == len(set(q['model_names'])) == 36
        assert meta['full_original_prior'] and meta['both_copies_use_full_original_prior']
        assert meta['shared_prior_constant_count'] == 4
        assert meta['calibrated_coordinates'] == [] and not meta['candidate_input_used']
        assert not meta['local_box_used'] and not meta['sample_subsetting_used']
        assert meta['native_tolerances_exact'] == [[1, 1000]]*18
        assert meta['pair_separation_tolerances_exact'] == [[1, 500]]*18
        assert meta['native_accuracy_relation_strict'] is False and meta['pair_separation_strict'] is True
        assert q['smt2'].endswith('(assert '+meta['pair_separation_expression']+')\n')
        assert meta['pair_separation_expression'] == '(not '+meta['accuracy_relation']['expression']+')'
        assert meta['angular_threshold_count'] == 3
        assert meta['sat_proves_actual_ambiguity'] == (mode != 'outer')
        assert meta['unsat_proves_no_actual_ambiguity'] == (mode != 'inner')
        assert meta['backend_invocations'] == meta['inverse_solver_calls'] == meta['optical_model_evaluations'] == 0
        assert meta['arbitrary_feasible_candidate_accuracy_proved'] is False
        for prefix, physical in zip(('left_', 'right_'), q['physical_mappings']):
            assert len(physical) == 18 and all(v.startswith(prefix) for v in physical.values())
        declared = [line for line in q['smt2'].splitlines() if line.startswith('(declare-fun ')]
        assert len(declared) == len(set(declared))
    exact = copies['exact']['metadata']
    assert exact['angular_accuracy_constant_count'] == 3
    assert exact['angular_constant_exponents'] == [10000, 90000, 180000]
    assert exact['angular_constant_defining_constraints_degree_at_most'] == 2
    assert exact['native_separation_polynomial_degree_at_most'] == 6
    groups.append('18/36 free native parameters, shared caps, exact doubled tolerances and three angular constants')

    for q in compiled:
        assert q['metadata']['sample_indices'] == list(indices)
        assert q['metadata']['all_supplied_samples_used_in_every_copy']
        for copy in q['metadata']['optical_copies_metadata']:
            assert copy['sample_indices'] == list(indices)
            for i, row in enumerate(copy['observations']):
                assert row['index'] == indices[i]
                assert [a['observation_expression'] for a in row['axes']] == list(map(native.rational, observations[i]))
                for axis in ('x', 'y'):
                    for side in ('lower', 'upper'):
                        assert copy['constraint_labels'].count(f'{axis}_{indices[i]}:observation_{side}') == 1
        assert 'check-sat' not in q['smt2'] and 'get-model' not in q['smt2'] and 'set-option' not in q['smt2']
        assert q['query_sha256'] == hashlib.sha256(q['smt2'].encode()).hexdigest()
        json.dumps(q, allow_nan=False)
    changed = list(observations); changed[-1] = (F(0), observations[-1][1])
    altered = query.build_ambiguity_query(changed, eta=eta, sample_indices=indices)
    assert altered['query_sha256'] != copies['exact']['query_sha256']
    assert altered['input_sha256'] != copies['exact']['input_sha256']
    groups.append('every observation and common allowance bind both copies; all formulas parse as polynomial QF_NRA')

    for mode in ('outer', 'inner'):
        meta = copies[mode]['metadata']
        assert meta['angular_accuracy_constant_count'] == 0
        assert meta['native_separation_polynomial_degree_at_most'] == 4
        assert meta['accuracy_relation']['declarations'] == []
        assert meta['accuracy_relation']['assertions'] == []
        for row in meta['rational_thresholds']:
            angle = F(*row['angle_pi_fraction'])
            fresh = native.tangent_isolator(angle)
            lower, upper = fresh['isolating_interval']
            lo, hi = F(*row['lower']), F(*row['upper'])
            assert 0 <= lo <= lower < upper <= hi
            assert F(*row['encoded_threshold']) == (lo if mode == 'outer' else hi)
            assert row['lower_strictly_below_exact_tangent'] and row['upper_strictly_above_exact_tangent']
            # Exact rational algebra verifies the ordering of squared cuts
            # for several denominators and points in the isolating interval.
            for p in (F(0), F(1, 3), F(7, 2)):
                for t in (lower, (lower+upper)/2, upper):
                    assert lo*lo*p*p <= t*t*p*p <= hi*hi*p*p
    groups.append('rational inner/outer tangent cuts replay exact isolators and preserve one-sided decision scope')

    boundaries = []
    for label, index, tau, mode, edge, wanted in (
        ('distance_closed_edge', 12, F(1, 2), 'exact', True, 'unsat'),
        ('distance_strict_outside', 12, F(1, 2), 'exact', False, 'sat'),
        ('beam_closed_edge', 14, F(45, 2), 'exact', True, 'unsat'),
        ('beam_strict_outside', 14, F(45, 2), 'exact', False, 'sat'),
        ('outer_edge_is_not_ambiguity', 14, F(45, 2), 'outer', True, 'sat'),
        ('inner_excludes_exact_edge', 14, F(45, 2), 'inner', True, 'unsat'),
        ('inner_accepts_strict_outside', 14, F(45, 2), 'inner', False, 'sat')):
        text = _predicate(index, tau, mode, edge)
        result = backend.solve_smt2(text, logic='QF_NRA', timeout_ms=2000, memory_mb=256, hard_wall_seconds=4)
        assert result['status'] == wanted, (label, result)
        boundaries.append(dict(name=label, expected=wanted, status=result['status'],
                               query_sha256=hashlib.sha256(text.encode()).hexdigest()))
    groups.append('seven bounded exact boundary-predicate decisions; no optical case was solved')

    invalid = [lambda: query.build_feasibility_query([], eta=0),
        lambda: query.build_feasibility_query([[0, 1, 2]], eta=0),
        lambda: query.build_feasibility_query([[0., 1]], eta=0),
        lambda: query.build_feasibility_query([[False, 0]], eta=0),
        lambda: query.build_feasibility_query([[0, 0]], eta=-1),
        lambda: query.build_feasibility_query([[0, 0]], eta=0.),
        lambda: query.build_feasibility_query([[0, 0]], eta=0, grid='arange'),
        lambda: query.build_feasibility_query([[0, 0]], eta=0, sample_indices=[True]),
        lambda: query.build_feasibility_query(observations, eta=0, sample_indices=[0, 0, 1]),
        lambda: query.build_feasibility_query(observations, eta=0, sample_indices=[0]),
        lambda: query.build_ambiguity_query([[0, 0]], eta=0, tolerance=0),
        lambda: query.build_ambiguity_query([[0, 0]], eta=0, tolerance=.001),
        lambda: query.build_ambiguity_query([[0, 0]], eta=0, tolerance=True),
        lambda: query.build_ambiguity_query([[0, 0]], eta=0, tolerance=[F(1)]*17),
        lambda: query.build_ambiguity_query([[0, 0]], eta=0, separator='approximate'),
        lambda: query.build_ambiguity_query([[0, 0]], eta=0, threshold_bits=True)]
    for call in invalid:
        _reject(call)
    groups.append('sixteen exact-input, clock, sample-coverage and separator validation controls')
    return dict(status='PASS', groups=groups, count=len(groups), parsing=parsing,
                boundary_controls=boundaries, no_optical_case_solves=True, no_candidate_or_truth_input=True,
                source_sha256=hashlib.sha256(Path(query.__file__).read_bytes()).hexdigest(),
                test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = checks(); text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
