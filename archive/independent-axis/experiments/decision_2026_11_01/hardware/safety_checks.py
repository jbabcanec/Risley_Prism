"""Focused scope regression for the legacy hardware diagnostics.

The archived implementation is used only for numerical comparisons and to
reproduce unsafe legacy status gates. No broad recovery campaign is run.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import types
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from risley_lattice.model import battery_cases, vec2pat
H = importlib.import_module('risley_lattice.hardware')
BASELINE = ROOT / 'experiments/results/lisa_2026_09_10/full_replay_v1/source_snapshot/risley_lattice/hardware.py'


def unresolved(result):
    assert result['verdict'] == 'UNRESOLVED'
    assert result['actual_record_decision'] == 'UNRESOLVED'
    assert result['global_accuracy'] == 'unresolved'


def main():
    start = time.perf_counter()
    old = types.ModuleType('risley_lattice._hardware_scope_baseline')
    old.__package__ = 'risley_lattice'
    exec(compile(BASELINE.read_bytes(), str(BASELINE), 'exec'), old.__dict__)
    x = battery_cases()[0]
    y = vec2pat(x)
    fake = {'ok': True, 'A': np.zeros(18), 'B': np.zeros(18), 'eta_star': 1.0}
    checks = []

    previous = old.hardware_verdict(x, y, 1e-8, sheet=fake)
    current = H.hardware_verdict(x, y, 1e-8, sheet=fake)
    assert previous['verdict'] == 'SOLVED'
    unresolved(current)
    assert current['sheet_source'] == 'caller_supplied_unverified'
    assert not current['sheet_input_binding_verified']
    assert np.array_equal(previous['bounds'], current['bounds'])
    assert previous['floors'] == current['floors']
    for name in previous['pairs']:
        for key in ('g_infeasible', 'g_actual', 'T_hw'):
            assert previous['pairs'][name][key] == current['pairs'][name][key]
    checks.append(dict(name='unverified_zero_sheet_cannot_solve', old=previous['verdict'],
                       new=current['verdict'], numeric_bounds_floors_frontiers_unchanged=True))

    changed_record = H.hardware_verdict(x, y+100, 1e-8, sheet=fake)
    unresolved(changed_record)
    assert not changed_record['sheet_input_binding_verified']
    checks.append(dict(name='same_unbound_sheet_on_other_record_stays_unresolved'))

    collision = x.copy(); collision[0] = collision[1]
    pattern = vec2pat(collision)
    old_collision = old.hardware_verdict(collision, pattern, 0.0, sheet=fake)
    new_collision = H.hardware_verdict(collision, pattern, 0.0, sheet=fake)
    assert old_collision['verdict'] == 'IMPOSSIBLE'
    unresolved(new_collision)
    pair = new_collision['pairs']['N1N2']
    assert pair['exact_collision'] and pair['resolvable'] is None
    assert not pair['screen_triggered'] and not new_collision['pair_screens']
    checks.append(dict(name='exact_collision_zero_error_is_not_impossible',
                       old=old_collision['verdict'], new=new_collision['verdict']))

    floor = H.hardware_verdict(x, y, 1e-8, sheet=fake, tol=1e-16)
    unresolved(floor)
    assert floor['minimax_proposals_over_scaled_target']
    checks.append(dict(name='common_data_floor_is_not_actual_record_impossibility'))

    # Evaluate a real local certificate at a declared ceiling. Replace only
    # the expensive ceiling SEARCH, not the certificate or its arithmetic.
    def fixed_ceiling(point, record, mask, *, preconditioner):
        return H.formula_sheet2_at(point, record, 1e-8, mask,
                                   preconditioner=preconditioner)
    with patch.object(H, 'formula_sheet2', side_effect=fixed_ceiling):
        local = H.hardware_verdict(x, y, 1e-8)
    unresolved(local)
    assert local['assessment'] == 'conditional_local_bound'
    assert local['sheet_prediction_within_scaled_target']
    assert local['sheet_input_binding_verified']
    checks.append(dict(name='evaluated_local_bound_cannot_solve_globally',
                       max_native_bound=float(max(local['bounds']))))

    rejections = []
    for name, kwargs in (
            ('nonstandard_clock', {'T': 20.0}),
            ('wrong_record_length', {'pattern': np.zeros((320, 2))}),
            ('wrong_mask_length', {'smask': np.ones(199, bool)}),
            ('empty_mask', {'smask': np.zeros(200, bool)}),
            ('negative_sheet_coefficient', {'sheet': {**fake, 'A': -np.ones(18)}})):
        args = dict(x18=x, pattern=y, eps_hw=1e-8, sheet=fake)
        args.update(kwargs)
        try:
            H.hardware_verdict(**args)
        except ValueError as error:
            rejections.append(dict(name=name, reason=str(error)))
        else:
            raise AssertionError(name)
    output = dict(passed=True, scope='legacy diagnostic status and scope controls',
        actual_record_optical_recovery_proved=False,
        baseline_scope='archived numerical comparison; not asserted byte-identical pre-edit source',
        baseline_sha256=hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                       for name in ('risley_lattice/hardware.py',
                                    'experiments/decision_2026_11_01/hardware/safety_checks.py')},
        checks=checks, input_rejections=rejections, seconds=time.perf_counter()-start)
    Path(__file__).with_suffix('.json').write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(output, indent=2), flush=True)


if __name__ == '__main__':
    main()
