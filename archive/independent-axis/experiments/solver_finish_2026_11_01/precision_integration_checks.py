#!/usr/bin/env python3
"""Exercise recover18 precision/assessment wiring with saved initial fits.

Only solve18 is mocked. Candidate discovery is bypassed, so these selected
development controls do not measure an end-to-end blind recovery rate.
Precision refinement and interval point assessment execute their real code.
Synthetic truths generate observations and score outputs only.
"""
import os

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from recovery_checks import CONTROLS, read_source, target
from risley_lattice.model import vec2pat
from risley_lattice.recover import recover18

ETA = 1e-8
TOLERANCE = 0.001
WATCHED = (
    'risley_lattice/recover.py', 'risley_lattice/precision.py',
    'risley_lattice/solve.py', 'risley_lattice/model.py',
    'risley_lattice/fmodel.py', 'risley_lattice/separable.py',
    'experiments/solver_finish_2026_11_01/recovery_checks.py',
    'experiments/solver_finish_2026_11_01/agent_completion/polish_probe.py',
    'experiments/solver_finish_2026_11_01/precision_integration_checks.py',
)


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in WATCHED}


def exercise(case):
    initial, provenance = read_source(case, 'initial')
    truth, observations, duration = target(case)
    initial_residual = vec2pat(initial, len(observations), duration) - observations
    initial_mse = float(np.mean(initial_residual**2))
    # This supplied solve result covers the full record. It does not attempt
    # to reproduce an unarchived historical spectral remasking decision.
    retained = np.ones(len(observations), dtype=bool)

    def saved_candidate(pattern, *, completion, frontend, raw_lines):
        assert np.array_equal(pattern, observations)
        assert completion == 'hybrid' and frontend == 'pencil' and raw_lines is None
        return initial.copy(), initial_mse, 'saved-initial', {'mask': retained.copy()}

    started = time.perf_counter()
    with patch('risley_lattice.solve.solve18', side_effect=saved_candidate) as discovery:
        result = recover18(observations, eta=ETA, certify=False)
        assert discovery.call_count == 1
    seconds = time.perf_counter() - started

    stages = result['refinement']
    assert 1 <= len(stages) <= 2, (case, stages)
    assert stages[0]['stage'] == 'precision'
    assert 0 < stages[0]['nfev'] <= 250
    first_cost = min(initial_mse, stages[0]['proposal_mse'])
    should_extend = stages[0]['nfev'] == 250 and first_cost > 1e-20
    assert (len(stages) == 2) == should_extend, (case, stages)
    if should_extend:
        assert stages[1]['stage'] == 'precision-extension'
        assert 0 < stages[1]['nfev'] <= 750
    for stage in stages:
        assert stage['prefix_points'] == min(200, len(observations))
        assert stage['accuracy_certified'] is False
    total_nfev = sum(stage['nfev'] for stage in stages)
    assert total_nfev <= 1000
    assert result['numerical_fit']['full_mse'] < initial_mse
    assert result['numerical_fit']['retained_samples'] == len(observations)
    assert result['numerical_fit']['total_samples'] == len(observations)
    assert result['grid']['all_samples'] is True
    assert result['compatibility']['status'] == 'proved_compatible', (case, result)
    assert result['compatibility']['residual_upper'] <= ETA
    assert result['physical_branch']['status'] == 'certified'
    assert result['local_certificate']['status'] == 'not_requested'
    assert result['global_accuracy'] == 'unresolved'
    # No truth is consulted until the real wrapper/refinement has returned.
    estimate = np.asarray(result['parameters'])
    max_error = float(np.max(np.abs(estimate - truth)))
    assert max_error < TOLERANCE, (case, max_error)

    # The opt-out must retain the supplied estimate and do no refinement.
    with patch('risley_lattice.solve.solve18', side_effect=saved_candidate) as discovery:
        without_polish = recover18(observations, eta=ETA, polish=False, certify=False)
        assert discovery.call_count == 1
    assert without_polish['refinement'] == []
    assert np.array_equal(without_polish['parameters'], initial)
    assert without_polish['compatibility']['status'] == 'proved_incompatible'
    assert without_polish['global_accuracy'] == 'unresolved'

    row = {
        'case': case, 'source': provenance, 'seconds': seconds,
        'mocked_component': 'solve18 only; saved initial estimate and full-record boolean mask',
        'mask_provenance': 'explicit full-record test scope; historical spectral remasking was not reconstructed',
        'initial_full_mse': initial_mse,
        'initial_max_native_error_scored_after': float(np.max(np.abs(initial - truth))),
        'final_max_native_error_scored_after': max_error,
        'expected_extension_from_record_only': should_extend,
        'total_prefix_nfev': total_nfev,
        'opt_out_verified': True,
        'unpolished_compatibility': without_polish['compatibility'],
        'result': result,
    }
    print(json.dumps({key: row[key] for key in (
        'case', 'seconds', 'initial_full_mse', 'final_max_native_error_scored_after',
        'expected_extension_from_record_only', 'total_prefix_nfev')}), flush=True)
    return row


def main():
    started = time.perf_counter()
    hashes = source_hashes()
    rows = [exercise(case) for case in CONTROLS]
    unchanged = hashes == source_hashes()
    assert unchanged, 'Relevant source changed during the integration check'
    report = {
        'passed': True,
        'scope': 'independent-axis wrapper integration on three selected development controls',
        'blind_recovery_rate_evidence': False,
        'truth_usage': 'observation generation and scoring after wrapper execution only',
        'mock_policy': 'only solve18 candidate discovery is mocked; refinement and assessment are real',
        'eta': ETA, 'native_scoring_tolerance': TOLERANCE,
        'certificate_requested': False,
        'source_sha256_at_start': hashes, 'sources_unchanged_during_run': unchanged,
        'seconds': time.perf_counter() - started, 'controls': rows,
    }
    destination = Path(__file__).with_suffix('.json')
    destination.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'passed': True, 'controls': len(rows),
                      'seconds': report['seconds'], 'evidence': str(destination)}), flush=True)


if __name__ == '__main__':
    main()
