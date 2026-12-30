"""Focused actual-record noise-regime boundary and scope controls."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
from unittest.mock import patch
import argparse
import json
import os
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from risley_lattice.model import LO, HI
from risley_lattice.ivx import MarginError
from risley_lattice.noise_regime import (
    certify_ambiguity_regime, certify_flat_record_regime, regime_applies)


def checks():
    groups = []
    flat = certify_flat_record_regime([[0, 0], [2, -2]], tolerance=F(1, 1000))
    assert flat['eta_min_exact'] == [1, 1]
    assert flat['constant_source_exact'] == [[1, 1], [-1, 1]]
    assert regime_applies(flat, F(1))
    assert not regime_applies(flat, F(1)-F(1, 10**30))
    assert regime_applies(flat, F(1)+F(1, 10**30))
    assert flat['below_threshold'] == 'UNRESOLVED'
    groups.append('closed exact threshold and no below-threshold inference')

    for record, source, threshold in (
            ([[6, 0], [8, 0]], [[5, 1], [0, 1]], [3, 1]),
            ([[-9, 0], [-7, 0]], [[-5, 1], [0, 1]], [4, 1]),
            ([[F(1, 3), F(2, 7)]], [[1, 3], [2, 7]], [0, 1])):
        proof = certify_flat_record_regime(record)
        assert proof['constant_source_exact'] == source
        assert proof['eta_min_exact'] == threshold
        assert regime_applies(proof, F(*threshold))
    groups.append('source clipping, rational non-binary witnesses and zero-noise threshold')

    changed = certify_flat_record_regime([[0, 0], [4, -2]])
    assert changed['eta_min_exact'] == [2, 1]
    assert changed['record_sha256'] != flat['record_sha256']
    assert changed['input_sha256'] != flat['input_sha256']
    assert not regime_applies(changed, 1)
    groups.append('actual-record binding changes the threshold')

    a = (LO+HI)/2
    a[3:9] = 0.; a[14:18] = 0.; a[0] = 0.
    b = a.copy(); b[0] = 1.
    record = [[0., 0.], [0., 0.]]
    equality = certify_ambiguity_regime(a, b, record, tolerance=F(1, 2))
    assert equality['status'] == 'UNRESOLVED'
    assert not regime_applies(equality, 1)
    assert equality['coordinate_minimax_lower_bounds_exact'][0] == [1, 2]
    strict = certify_ambiguity_regime(a, b, record, tolerance=F(1, 2)-F(1, 10**30))
    assert strict['status'] == 'CERTIFIED_AMBIGUITY_REGIME'
    eta = F(*strict['eta_min_exact'])
    assert regime_applies(strict, eta)
    assert not regime_applies(strict, eta/2)
    assert all(c['grid'] == 'ideal_k_over_20' and c['all_samples'] for c in strict['endpoint_checks'])
    shifted = certify_ambiguity_regime(a, b, [[1., 0.], [1., 0.]], tolerance=F(1, 4))
    assert F(*shifted['eta_min_exact']) >= 1
    assert shifted['record_sha256'] != strict['record_sha256']
    groups.append('fresh physical pair checks, strict 2tau equality, and changed-record residual')

    with patch('risley_lattice.noise_regime.forward_point_ideal',
               side_effect=MarginError('test_inconclusive_margin', 0)):
        refused = certify_ambiguity_regime(a, b, record)
    assert refused['status'] == 'UNRESOLVED'
    assert refused['eta_min_exact'] is None
    assert not regime_applies(refused, 10)
    groups.append('uncertified physical trace never becomes an impossibility decision')

    for field, value in (('model', 'coupled_vector'), ('grid', 'arange'),
                         ('status', 'UNRESOLVED'), ('schema', 'unrecognized')):
        other = deepcopy(flat); other[field] = value
        assert not regime_applies(other, 100)
    assert flat['original_prior'] and flat['unknown_coordinates'] == 18
    assert flat['minimum_is_only_for_flat_family']
    assert not flat['global_recovery_boundary_known']
    groups.append('model, clock, status and original-prior scope')

    invalid = [lambda: certify_flat_record_regime([]),
               lambda: certify_flat_record_regime([[0, float('nan')]]),
               lambda: certify_flat_record_regime([[True, 0]]),
               lambda: certify_flat_record_regime([[0, 0]], tolerance=0),
               lambda: certify_flat_record_regime([[0, 0]], tolerance=True),
               lambda: certify_flat_record_regime([[0, 0]], tolerance=[1, 2]),
               lambda: certify_flat_record_regime([[0, '0']]),
               lambda: certify_flat_record_regime([[0, 1j]]),
               lambda: regime_applies(flat, -1),
               lambda: regime_applies(flat, True)]
    outside = a.copy(); outside[0] = 4.
    invalid.append(lambda: certify_ambiguity_regime(a, outside, record))
    rational = list(a); rational[0] = F(1, 3)
    invalid.append(lambda: certify_ambiguity_regime(a, rational, record))
    for call in invalid:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input accepted')
    groups.append('12 invalid-input controls')
    json.dumps([flat, strict, shifted], allow_nan=False)
    return dict(status='PASS', groups=groups, count=len(groups), model='independent_axis',
                no_global_recovery_claim=True, no_case_search=True,
                source_hashes=flat['source_hashes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = checks()
    text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
