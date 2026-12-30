"""Small deterministic checks of regional affine exclusion, not inverse fitting.

Hard cap: 180 seconds including imports, interval evaluations and LP proposals.
Saved truth vectors define fixtures only; all four affine parameters remain free
in each tested exclusion. The observations are interval-point midpoints, with
an allowance covering their certified arithmetic error. No recovery is run.
"""
import os
for _thread_env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_thread_env] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

START = time.monotonic()
def _deadline():
    print('Affine exclusion check exceeded its 180-second hard cap', flush=True)
    os._exit(124)
WATCHDOG = threading.Timer(180., _deadline)
WATCHDOG.daemon = True
WATCHDOG.start()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.codex-deps'))
import numpy as np
from risley_lattice.fmodel import forward_iv
from risley_lattice.model import RG, LO, HI
from risley_lattice.affine_exclusion import (
    LINEAR, affine_relaxation, certify_affine_exclusion,
    verify_dual, verify_residual_direction)


def _json(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)


def _saved_centers():
    wanted = {29640, 723421, 367816}
    source = ROOT / 'experiments/results/lisa_2026_09_10/local_identifiability_all.jsonl'
    found = {}
    with source.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['case'] in wanted:
                found[row['case']] = np.array(row['center'], dtype=float)
                if len(found) == len(wanted): break
    assert set(found) == wanted
    return found, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/results/algebraic_2026_09_16/affine_exclusion.json')
    args = parser.parse_args()
    fixtures, source = _saved_centers()
    zero = fixtures[29640].copy(); zero[3] = 0.
    fixtures['zero_first_wedge_control'] = zero
    records = []
    n_points, duration = 96, 4.8
    for identity, truth in fixtures.items():
        fm, fr, _, _, point_margins = forward_iv(truth, np.zeros(18), n_points=n_points, time_limit=duration)
        pattern = fm.reshape(n_points, 2)
        eta = max(1e-8, 2 * float(np.max(fr)))
        radii = 1e-10 * RG; radii[LINEAR] = 0.
        feasible, feasible_lp = certify_affine_exclusion(truth, radii, pattern, eta,
                                                       time_limit=duration, lp_time_limit=10.)
        assert not feasible['excluded'], f'Excluded known feasible case {identity}'
        assert feasible['proposal']['success']
        shifted = truth.copy()
        prism = int(np.argmax(abs(truth[3:6])))
        shifted[prism] += .12 if truth[prism] < HI[prism] - .12 else -.12
        excluded, wrong_lp = certify_affine_exclusion(shifted, radii, pattern, eta,
                                                     time_limit=duration, lp_time_limit=10.)
        assert excluded['excluded'], f'Failed to exclude shifted box {identity}'
        # Verify stored proposal multipliers again through the public checker.
        replay = verify_dual(wrong_lp, excluded['multipliers'])
        assert replay == excluded['dual']
        support_replay = verify_residual_direction(wrong_lp, excluded['direction'])
        assert support_replay == excluded['support']
        coordinate_bounds = [verify_dual(feasible_lp, np.zeros(len(feasible_lp['h'])),
                                         np.eye(4)[j])['upper_bound'] for j in range(4)]
        assert coordinate_bounds == [1.] * 4
        invisible_control = None
        if identity == 'zero_first_wedge_control':
            invisible = truth.copy()
            invisible[0] += .12 if truth[0] < HI[0] - .12 else -.12
            invisible_control, _ = certify_affine_exclusion(
                invisible, radii, pattern, eta, time_limit=duration, lp_time_limit=10.)
            assert not invisible_control['excluded'], 'Excluded a genuinely invisible zero-wedge speed'
        records.append(dict(case=identity, truth=truth, n_points=n_points, T=duration, eta=eta,
                            generator_error_bound=float(np.max(fr)),
                            point_margins=point_margins, known_feasible=feasible,
                            shifted_coordinate=prism, shifted=excluded,
                            invisible_speed_control=invisible_control,
                            relaxation=wrong_lp,
                            pattern_sha256=hashlib.sha256(pattern.tobytes()).hexdigest(),
                            neutral_coordinate_bounds=coordinate_bounds))
        print(f'{identity}: feasible retained; shifted box excluded; support lower={excluded["support"]["residual_lower_bound"]:.6g}', flush=True)
    # A large allowance must make this previously excluded region compatible
    # with the center z=0 of the affine prior, so no valid dual can exclude it.
    last = records[-1]
    wide_eta = max(last['relaxation']['d'].max(), -last['relaxation']['d'].min()) + max(last['relaxation']['e0']) + 1.
    wide = affine_relaxation(last['relaxation']['center'], radii, pattern, wide_eta, time_limit=duration)
    wide_check = verify_dual(wide, last['shifted']['multipliers'])
    assert not wide_check['excluded']
    negative_rejected = False
    try: verify_dual(wide, -np.ones(len(wide['h'])))
    except ValueError: negative_rejected = True
    assert negative_rejected
    argument_rejected = False
    outside = zero.copy(); outside[0] = 1e10
    try: affine_relaxation(outside, radii, pattern, eta, time_limit=duration)
    except ValueError as error: argument_rejected = 'A-libm' in str(error)
    assert argument_rejected
    files = ['risley_lattice/affine_exclusion.py', 'experiments/affine_exclusion_check.py',
             'risley_lattice/fmodel.py', 'risley_lattice/ivx.py', 'risley_lattice/model.py']
    payload = dict(passed=True, fixtures=len(records), known_feasible_retained=len(records),
                   shifted_boxes_excluded=len(records), full18_unknowns=True,
                   all_affine_prior_retained=True, no_recovery_runs=True,
                   seconds=time.monotonic()-START, hard_wall_seconds=180,
                   source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
                   wide_eta_control=wide_check, negative_multiplier_rejected=negative_rejected,
                   out_of_libm_domain_rejected=argument_rejected,
                   records=records,
                   scope='Truth-assisted fixture checks of one-box exclusion; no population, global containment, or recovery claim',
                   arithmetic='Coefficient intervals rely on ivx A-fp/A-libm; final dual/support arithmetic uses exact Fraction')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, default=_json, indent=2), encoding='utf-8')
    print(json.dumps({k:payload[k] for k in ('passed','fixtures','known_feasible_retained','shifted_boxes_excluded','seconds')}), flush=True)
    WATCHDOG.cancel()


if __name__ == '__main__': main()
