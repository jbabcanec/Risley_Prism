"""Fixed-evidence controls for reusable global-cover bounds; no case search."""
from pathlib import Path
from fractions import Fraction as F
from unittest.mock import patch
from bisect import bisect_left, bisect_right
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
from risley_lattice import global_cover_bound as bound


def _reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Corrupted evidence or invalid input was accepted')


def _decode_controls(result):
    """Independent integer-grid checks across every retained component.

    Reconstruct the complete hull using modular coordinate digits. Check
    closed-child containment, the monotone inverse-sine endpoint predicates,
    and every ancestor beam lookup. Representative Fraction/bisect checks
    additionally bypass vectorized arithmetic and searchsorted.
    """
    path = bound.RECEIPT.with_name('signed_first_speed_half_01.remaining.bin')
    dtype = np.dtype([('key','<u8'),('phase','<u4')]+
                     [(v+str(j), '<i8') for j in range(3) for v in ('a','b')])
    state = np.fromfile(path, dtype=dtype)
    assert len(state) == 432554
    key = state['key'].astype(np.int64)
    old_key = key//2
    root = old_key//64
    digit = np.column_stack([root//1960000, root//1400 % 1400, root % 1400])
    n = np.empty((len(state), 3), dtype=np.int64)
    phase = np.empty_like(n)
    for j in range(3):
        # Bits at positions j and j+3 encode successive speed children.
        n[:, j] = 4*(digit[:, j] % 700-350)+(old_key//(2**j) % 2)+2*(old_key//(2**(j+3)) % 2)
        phase[:, j] = state['phase']//(16**j) % 16
    fine_n = n.copy(); fine_n[:, 0] = 2*n[:, 0]+key % 2
    assert np.all(fine_n[:, 0] >= 2*n[:, 0])
    assert np.all(fine_n[:, 0]+1 <= 2*n[:, 0]+2)
    assert np.array_equal(fine_n[:, 1:], n[:, 1:])
    parent_phase = phase//2
    assert np.all(phase >= 2*parent_phase)
    assert np.all(phase+1 <= 2*parent_phase+2)

    grid = json.loads((bound.BASE/'algebra/native_amplitude_angle_grid_v2.json').read_text())
    sine = np.asarray(grid['sine_integer_enclosures'], dtype=np.int64)
    amplitude_lo = np.column_stack([state['a'+str(j)] for j in range(3)])
    amplitude_hi = np.column_stack([state['b'+str(j)] for j in range(3)])
    al = np.searchsorted(sine[:, 1], amplitude_lo, side='right')-1
    ah = np.minimum(len(sine)-1, np.searchsorted(sine[:, 0], amplitude_hi, side='left'))
    assert np.all((0 <= al) & (al <= ah) & (ah < len(sine)))
    assert np.all(sine[al, 1] <= amplitude_lo)
    assert np.all((ah == len(sine)-1) | (sine[ah, 0] >= amplitude_hi))
    angle_lo = np.where(digit >= 700, al, -ah)
    angle_hi = np.where(digit >= 700, ah, -al)
    lower = list(map(F, bound.LO)); upper = list(map(F, bound.HI))
    for j, denominator in enumerate((800, 400, 400)):
        lower[j] = F(int(fine_n[:, j].min()), denominator)
        upper[j] = F(int(fine_n[:, j].max())+1, denominator)
        lower[3+j], upper[3+j] = F(int(angle_lo[:, j].min()), 128), F(int(angle_hi[:, j].max()), 128)
        lower[6+j] = -18+F(9*int(phase[:, j].min()), 4)
        upper[6+j] = -18+F(9*(int(phase[:, j].max())+1), 4)

    parent_code = old_key*512+parent_phase[:, 0]+8*parent_phase[:, 1]+64*parent_phase[:, 2]
    with np.load(bound.BASE/'algebra/zero_face_full_beam_bounds_verified/bounds.npz', allow_pickle=False) as beam:
        archive_code = beam['key'].astype(np.int64)*512+beam['phase']
        at = np.searchsorted(archive_code, parent_code)
        assert np.all(at < len(archive_code))
        assert np.array_equal(archive_code[at], parent_code)
        for j in range(2):
            lower[14+j] = F(int(beam['beam_lower_eighth_degrees'][at, j].min()), 8)
            upper[14+j] = F(int(beam['beam_upper_eighth_degrees'][at, j].max()), 8)
    assert lower == [F(*v) for v in result['bound']['envelope_lower_exact']]
    assert upper == [F(*v) for v in result['bound']['envelope_upper_exact']]

    sine_lo = list(map(int, sine[:, 0])); sine_hi = list(map(int, sine[:, 1]))
    representative_ids = np.unique(np.linspace(0, len(state)-1, 513, dtype=int))
    for i in representative_ids:
        old = int(state[i]['key'])//2
        root_id, child = divmod(old, 64)
        categories = (root_id//1400**2, root_id//1400 % 1400, root_id % 1400)
        for j, category in enumerate(categories):
            start = F(category % 700-350, 100)
            start += F((child//(8*2**j)) % 2, 200)+F((child//2**j) % 2, 400)
            if j == 0:
                start += F(int(state[i]['key']) % 2, 800)
            assert start == F(int(fine_n[i, j]), 800 if j == 0 else 400)
            assert bisect_right(sine_hi, int(amplitude_lo[i, j]))-1 == al[i, j]
            assert min(len(sine)-1, bisect_left(sine_lo, int(amplitude_hi[i, j]))) == ah[i, j]
    return dict(all_component_count=len(state), independently_checked_representatives=len(representative_ids),
                exact_parent_speed_and_phase_containment=True, inverse_sine_endpoint_predicates=True,
                every_ancestor_beam_lookup_checked=True, complete_native_hull_matches=True)


def checks():
    started = time.monotonic()
    record_path = ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record = json.loads(record_path.read_text())
    y = np.array(record['positions']); eta0 = F(record['eta'])
    result = bound.completed_cover_bound(y, eta=eta0, tolerance=F(1, 1000))
    assert result['status'] == 'CERTIFIED_GLOBAL_ERROR_BOUND'
    whole = result['bound']
    assert whole['all_compatible_systems_enclosed']
    assert not whole['compatible_system_exists_proved']
    assert not whole['estimate_compatibility_proved']
    assert whole['coordinates_within_tolerance'] == [False]*18
    assert not whole['within_requested_tolerance']
    assert F(*whole['native_error_bounds_exact'][12]) == 75
    assert whole['failed_bound_is_not_impossibility']
    assert whole['evidence']['retained_labels'] == 432554
    assert whole['evidence']['historical_arithmetic_freshly_replayed'] is False
    groups = ['complete authenticated cover gives no .001 or existence claim']

    outside = bound.completed_cover_bound(y, eta=eta0+F(1, 10**80))
    assert outside['status'] == 'OUTSIDE_CERTIFIED_REGIME' and outside['bound'] is None
    changed = y.copy(); changed[0, 0] = np.nextafter(changed[0, 0], np.inf)
    displacement = abs(F(float(changed[0, 0]))-F(float(y[0, 0])))
    assert 0 < displacement < eta0
    outside = bound.completed_cover_bound(changed, eta=eta0)
    assert outside['bound'] is None
    reused = bound.completed_cover_bound(changed, eta=eta0-displacement)
    assert reused['status'] == 'CERTIFIED_GLOBAL_ERROR_BOUND'
    assert reused['noise_regime']['record_displacement_exact'] == bound.pair(displacement)
    assert reused['bound']['native_error_bounds_exact'] == whole['native_error_bounds_exact']
    far = y.copy(); far[-1, -1] += 1.
    assert bound.completed_cover_bound(far, eta=0)['bound'] is None
    assert bound.completed_cover_bound(y[:-1], eta=0)['reason'] == 'different_sample_count'
    groups.append('exact closed noise boundary and actual-record displacement')

    original_sha = bound.sha
    with patch.object(bound, 'sha', side_effect=lambda path: '0'*64 if Path(path) == bound.RECEIPT else original_sha(path)):
        _reject(lambda: bound.completed_cover_bound(y, eta=0))
    proof = json.loads(bound.RECEIPT.read_text())
    dependency = bound.BASE/'algebra/native_amplitude_angle_grid_v2.json'
    with patch.object(bound, 'sha', side_effect=lambda path: '0'*64 if Path(path) == dependency else original_sha(path)):
        _reject(lambda: bound._dependencies(proof))
    bad = json.loads(json.dumps(proof))
    first = next(iter(bad['source_hashes']))
    bad['scan_input_hashes'][first] = '0'*64
    _reject(lambda: bound._dependencies(bad))
    groups.append('corrupted receipt, dependency and conflicting hash are rejected without file edits')

    decoded = _decode_controls(result)
    groups.append('every retained label decoded and complete 18-coordinate hull independently reconstructed')

    for record_value, eta in (([], 0), ([[False, True]], 0), ([[0, float('nan')]], 0), (y, -1), (y, True)):
        _reject(lambda value=record_value, noise=eta: bound.completed_cover_bound(value, eta=noise))
    _reject(lambda: bound.original_prior_bound(tolerance=0))
    _reject(lambda: bound.original_prior_bound(tolerance=True))
    prior = bound.original_prior_bound(tolerance=F(1, 1000))
    assert not prior['within_requested_tolerance']
    assert prior['unknown_coordinates'] == 18 and prior['model'] == 'independent_axis'
    groups.append('invalid inputs and full-prior fallback preserve scope')
    large_integer = 2**53+1
    for value in ([[large_integer, 0]], [[large_integer, 0.0]]):
        _reject(lambda observations=value: bound.completed_cover_bound(observations, eta=0))
    assert bound._scalar(large_integer) == F(large_integer)
    assert bound._scalar(np.uint64(2**63+1)) == F(2**63+1)
    assert F(float(bound._record([[2**53, 0]])[0, 0])) == F(2**53)
    assert bound.original_prior_bound(tolerance=large_integer)['tolerance_exact'] == [[large_integer, 1]]*18
    extended_precision_available = np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant
    if extended_precision_available:
        extended = np.longdouble(1)+np.finfo(np.longdouble).eps
        _reject(lambda: bound.completed_cover_bound(np.array([[extended, 0]], dtype=np.longdouble), eta=0))
        _reject(lambda: bound._scalar(extended))
    groups.append('lossy integer and extended-float input conversions are rejected; integer allowances stay exact')
    return dict(status='PASS', groups=groups, count=len(groups), decoding_controls=decoded,
                source_sha256=hashlib.sha256(Path(bound.__file__).read_bytes()).hexdigest(),
                test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                receipt_sha256=bound.RECEIPT_SHA, dependencies_checked=whole['evidence']['dependencies_checked'],
                extended_precision_available=extended_precision_available,
                no_search=True, no_recovery_or_impossibility_claim=True, seconds=time.monotonic()-started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path)
    args = parser.parse_args(); result = checks(); text = json.dumps(result, indent=2)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    print(text)
