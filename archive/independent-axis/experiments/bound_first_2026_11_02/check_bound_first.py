"""Bound-first integration controls using existing evidence; no case search."""
from pathlib import Path
from fractions import Fraction as F
from unittest.mock import patch
from contextlib import ExitStack
import argparse
import hashlib
import json
import os
import sys
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from risley_lattice import bound_first
from risley_lattice.noise_regime import certify_ambiguity_regime


def _no_search():
    stack = ExitStack()
    for name in ('subprocess.Popen', 'risley_lattice.recover.recover18',
                 'risley_lattice.solve.solve18', 'risley_lattice.global_decision.global_decision18',
                 'risley_lattice.ambiguity_search.find_actual_ambiguity',
                 'scipy.optimize.least_squares', 'scipy.optimize.differential_evolution'):
        stack.enter_context(patch(name, side_effect=AssertionError('Unexpected search: '+name)))
    return stack


def _unknown(result):
    assert result['status'] == 'OUTSIDE_CERTIFIED_REGIME'
    assert result['can_recover'] is None and result['parameters'] is None
    assert result['search_launched'] is False


def checks():
    started = time.monotonic()
    groups = []
    pair_path = ROOT/'experiments/decision_2026_11_01/ambiguity/371451_ideal_final.json'
    saved_pair = json.loads(pair_path.read_text())
    observations = saved_pair['inputs']['pattern']
    endpoints = saved_pair['result']['endpoints']
    # Recompute the proof from the observations and endpoint proposals only;
    # an archived status or tolerance is never imported as current evidence.
    regime = certify_ambiguity_regime(*endpoints, observations, tolerance=F(1, 1000))
    assert regime['status'] == 'CERTIFIED_AMBIGUITY_REGIME'
    threshold = F(*regime['eta_min_exact'])
    assert threshold > F(1, 10**80)
    with _no_search():
        negative = bound_first.bound_first18(observations, eta=threshold,
                                            ambiguity_endpoints=endpoints)
        assert negative['status'] == 'NOT_RECOVERABLE' and negative['can_recover'] is False
        assert negative['parameters'] is None and negative['search_launched'] is False
        assert negative['ambiguity_evidence']['eta_min_exact'] == regime['eta_min_exact']
        below = bound_first.bound_first18(observations, eta=threshold-F(1, 10**80),
                                         ambiguity_endpoints=endpoints)
        _unknown(below)
        assert below['reason'].endswith('not_an_impossibility_claim')
        groups.append('existing actual-record pair: exact closed threshold and immediately below')

        flat = bound_first.bound_first18([[0., 0.], [2., -2.]], eta=1)
        assert flat['status'] == 'NOT_RECOVERABLE'
        assert flat['ambiguity_evidence']['route'] == 'analytic_flat_family'
        assert flat['ambiguity_evidence']['eta_min_exact'] == [1, 1]
        groups.append('analytic flat-family ambiguity is actual-record evidence')

        path = ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
        record = json.loads(path.read_text())
        insufficient = bound_first.bound_first18(record['positions'], eta=F(record['eta']),
                                                 use_completed_cover=True)
        _unknown(insufficient)
        cover = insufficient['bounds']['completed_global_cover']
        assert cover['status'] == 'CERTIFIED_GLOBAL_ERROR_BOUND'
        assert insufficient['coordinates_within_requested_tolerance'] == [False]*18
        assert F(*insufficient['available_global_native_error_bounds_exact'][12]) == 75
        assert cover['bound']['evidence']['retained_labels'] == 432554
        groups.append('frozen complete cover exposes insufficient global native accuracy')

        # This deliberately loose accuracy contains the whole prior. It tests
        # lifecycle semantics only and is not a useful-recovery milestone.
        wide = bound_first.bound_first18([[0., 0.], [0., 0.]], eta=F(1, 10**6), tolerance=1000)
        assert wide['status'] == 'SOLVED' and wide['can_recover'] is True
        assert wide['reason'] == 'complete_original_prior_bound_and_full_record_physical_existence'
        assert wide['estimate_point_check']['physical_branch'] == 'certified'
        assert F(wide['estimate_point_check']['residual_upper']) <= F(1, 10**6)
        incompatible = bound_first.bound_first18([[500., 500.]], eta=F(1, 10**8), tolerance=1000)
        _unknown(incompatible)
        assert incompatible['reason'] == 'accuracy_envelope_sufficient_but_physical_existence_not_established'
        groups.append('trivial wide-prior positive control and refusal without physical existence')

        # These limited mocks test only wrapper classification. They are not
        # optical proof fixtures and contribute no recovery evidence.
        conditional = dict(certified=True, parameters=[0.]*18,
            native_error_bounds_exact=[[1, 2000]]*18, full_original_prior=False,
            observation_consistency_assumed=True, estimate_compatibility_proved=False,
            domain_membership_must_be_independently_justified=True)
        scope_proof = json.loads((ROOT/'experiments/bound_first_2026_11_02/uniform18_conditional_fixture.json').read_text())
        with patch('risley_lattice.uniform18.verify_uniform18', return_value=scope_proof), \
             patch('risley_lattice.uniform18.solve_uniform18', return_value=conditional):
            scoped = bound_first.bound_first18([[0., 0.]], eta=0, uniform_regime={'mock_only': True},
                                             assume_declared_domain=True)
        assert scoped['status'] == 'CONDITIONAL_RECOVERY'
        assert scoped['status'] != 'SOLVED'
        assert 'conditional' in scoped['scope']
        assert scoped['bounds']['declared_hardware_regime']['observation_consistency_assumed']
        bad_bound = dict(conditional, native_error_bounds_exact=[bound_first.pair(F(1, 1000)+F(1, 10**80))]*18)
        with patch('risley_lattice.uniform18.verify_uniform18', return_value=scope_proof), \
             patch('risley_lattice.uniform18.solve_uniform18', return_value=bad_bound):
            refused = bound_first.bound_first18([[0., 0.]], eta=0, uniform_regime={'mock_only': True},
                                              assume_declared_domain=True)
        _unknown(refused)
        # A full-prior flat ambiguity does not automatically classify a
        # narrower declared domain whose membership excludes its witnesses.
        assert refused['status'] != 'NOT_RECOVERABLE'
        groups.append('declared-domain assumption stays conditional and exact requested tolerance is enforced')

        with patch('risley_lattice.uniform18.verify_uniform18', return_value=scope_proof), \
             patch('risley_lattice.uniform18.solve_uniform18', side_effect=AssertionError('Iteration before original-prior coverage')):
            missing_domain = bound_first.bound_first18(record['positions'], eta=0,
                                                       uniform_regime=scope_proof)
        _unknown(missing_domain)
        assert missing_domain['reason'] == 'complete_original_prior_cover_not_proved_inside_the_certified_regime'
        assert missing_domain['bounds']['global_domain_coverage']['proved'] is False
        assert missing_domain['bounds']['global_domain_coverage']['supplied_domain_is_not_assumed_to_contain_truth']
        groups.append('default refuses a smaller declared domain before iteration')

        # Exercise the existence guard after domain coverage independently
        # of the optical theorem, using explicitly synthetic wrapper returns.
        full_scope = dict(scope_proof,
            domain_lower_exact=list(map(bound_first.pair, map(F, bound_first.LO))),
            domain_upper_exact=list(map(bound_first.pair, map(F, bound_first.HI))))
        valid_native = ((bound_first.LO+bound_first.HI)/2).tolist()
        checked_estimate = dict(conditional, parameters=valid_native)
        with patch('risley_lattice.uniform18.verify_uniform18', return_value=full_scope), \
             patch('risley_lattice.uniform18.solve_uniform18', return_value=checked_estimate):
            no_existence = bound_first.bound_first18([[500., 500.]], eta=F(1, 10**8),
                                                     uniform_regime=full_scope)
        _unknown(no_existence)
        assert no_existence['bounds']['global_domain_coverage']['proved']
        assert no_existence['reason'] == 'global_accuracy_bound_met_but_physical_existence_not_established'
        groups.append('covered-domain accuracy alone cannot produce vacuous SOLVED')

        try:
            bound_first.bound_first18([[0., 0.], [2., -2.]], eta=0, uniform_regime={'certified': True})
        except ValueError:
            pass
        else:
            raise AssertionError('Caller status bypassed fresh regime verification')
        groups.append('forged certified flag cannot bypass fresh uniform proof replay')

        large_integer = 2**53+1
        for value in ([[large_integer, 0]], [[large_integer, 0.0]]):
            try:
                bound_first.bound_first18(value, eta=0)
            except ValueError:
                pass
            else:
                raise AssertionError('Integer observation was silently rounded before decision')
        exact_allowance = bound_first.bound_first18([[0., 0.]], eta=large_integer)
        assert exact_allowance['eta_exact'] == [large_integer, 1]
        assert exact_allowance['status'] == 'NOT_RECOVERABLE'
        extended_precision_available = np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant
        if extended_precision_available:
            extended = np.longdouble(1)+np.finfo(np.longdouble).eps
            for record_value, noise in ((np.array([[extended, 0]], dtype=np.longdouble), 0),
                                        ([[0., 0.]], extended)):
                try:
                    bound_first.bound_first18(record_value, eta=noise)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Extended precision input was silently rounded before decision')
        groups.append('lossy observation conversion refused and large integer noise allowance preserved exactly')

    output = dict(status='PASS', groups=groups, count=len(groups),
        actual_pair_fixture=str(pair_path.relative_to(ROOT)),
        actual_pair_fixture_sha256=hashlib.sha256(pair_path.read_bytes()).hexdigest(),
        verified_pair_threshold_exact=regime['eta_min_exact'],
        no_case_search=True, all_search_entrypoints_blocked_during_integration=True,
        wide_prior_positive_is_trivial_control_only=True,
        conditional_mock_is_wrapper_control_only=True,
        useful_global_point001_recovery_proved=False,
        extended_precision_available=extended_precision_available,
        source_sha256=hashlib.sha256(Path(bound_first.__file__).read_bytes()).hexdigest(),
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.monotonic()-started)
    json.dumps(output, allow_nan=False)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = checks(); text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
