"""Scalar proof controls and width budgets for ATTACK_STATE_CONTRACTION.

No optical model imports, physical-vector evaluation, observations, optimizer,
archive input, or optical inverse decision. All numbers are exact fractions
or outward integer-square-root bounds on scalar width expressions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction as F
import hashlib
import json
from math import isqrt
from pathlib import Path


NU = F(181, 100)
DELTA = (F(1, 2), F(1, 12), F(1, 440))
ACAP = (F(11, 8), F(2), F(2))
GCAP = (F(15), F(15), F(200))
PCAP = (F(8), F(1477, 32), F(4477, 16), F(708537, 8))
ECAP = (F(141, 7), F(4791, 56), F(13611, 28))
DEG_UP = F(11, 630)


def sqrt_upper(value, bits=512):
    """Outward scalar root bound, with an exact postcondition."""
    value = F(value)
    if value < 0:
        raise ValueError('Negative scalar radicand')
    denominator = 1 << bits
    scaled = (value.numerator * denominator * denominator) // value.denominator
    floor_root = isqrt(scaled)
    lower = F(floor_root, denominator)
    if lower * lower == value:
        return lower
    upper = F(floor_root + 1, denominator)
    if not lower * lower < value < upper * upper:
        raise AssertionError('Scalar square-root enclosure failed')
    return upper


def scalar_controls():
    checks = {}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks[name] = True

    check('c_derivative', F(1, 8) < F(3, 8)**2)
    check('m_derivative', F(9, 8)**3 < F(6, 5)**2)
    check('B_x_derivative', F(100, 69) < F(5, 4)**2)
    check('B_n_derivative', F(169, 69) < F(13, 8)**2)
    check('g_x_derivative', F(13, 10)**4 < 9 * F(69, 100)**3)
    check('g_n_derivative', F(13, 10)**2 < F(23, 10)**2 * F(69, 100)**3)
    check('h_x_coefficient', 1 + F(1, 3) * F(5, 4) == F(17, 12))
    check('h_s_coefficient', F(3, 8) + NU == F(437, 200))
    check('h_n_coefficient', F(1, 3) * F(13, 8) == F(13, 24))
    check('outgoing_s_coefficient', 1 + F(3, 8) == F(11, 8))
    check('intersection_margin', 1 - F(1, 3) * F(5, 4) == F(7, 12))
    for i in range(3):
        check(f'exit_position_cap_{i+1}',
              F(12, 7) * (PCAP[i] + F(15, 4)) == ECAP[i])
        check(f'flat_position_cap_{i+2}',
              ACAP[i] * (PCAP[i] + F(15, 4)) + GCAP[i] / DELTA[i] == PCAP[i+1])
    check('ghost_above_hull_lower', F(5, 4)**2 > F(3, 2)**2 - 1)
    check('ghost_below_hull_upper', F(5, 4)**2 + F(1, 3)**2 < F(3, 2)**2)
    check('ghost_not_true_root', F(77, 36) - F(25, 16) == F(83, 144) > 0)
    check('first_h_root_lower', F(237, 5)**2 < 2249)
    check('first_h_root_upper', F(225, 4)**2 > 3161)
    check('first_h_lower',
          (100 + 3 * F(237, 5)) / (5 * F(225, 4)) > F(43, 50))
    check('first_chi_upper', 1 - F(43, 50)**2 < F(13, 25)**2)
    check('first_c_lower', F(209, 20)**2 > 109)
    check('first_s_upper', 109 > 100)
    check('first_x_above_two_thirds',
          F(172, 209) - F(39, 250) == F(34849, 52250) > F(2, 3))
    check('critical_corner_B_lower', F(629, 225) > F(5, 3)**2)
    check('critical_corner_normal_upper', F(109, 100) < F(21, 20)**2)
    check('critical_corner_crossing', F(7, 6) > F(21, 20))
    check('critical_outgoing_above_two_thirds', F(100, 109) > F(2, 3)**2)
    check('beam_angle_prior_sufficient', F(2, 5) < F(5, 36) * 3)
    check('source_distance_geometry_choice', 200 - 50 == 2 * 75)
    for i, radicand in enumerate((F(0), F(1), F(2), F(1, 10**50), F(691, 1000))):
        bound = sqrt_upper(radicand)
        check(f'scalar_sqrt_upper_{i}', bound * bound >= radicand)
    # The root modulus reduces to b**2<=a*b for a>=b>=0.
    for i in range(1, 31):
        a, b = F(i + 7, 31), F(i, 31)
        check(f'root_modulus_algebra_{i}', b * b <= a * b)
    return checks


def width_budget(rho, horizon=F(10), clipped=True):
    """Equations (5)--(12), all18 native widths <=rho; no ray values."""
    rho, horizon = F(rho), F(horizon)
    if rho < 0 or horizon < 0:
        raise ValueError('Widths and horizon must be nonnegative')

    def cap(value, upper):
        return min(value, upper) if clipped else value

    normal = cap(DEG_UP * rho + F(1, 3) * (F(44, 7) * horizon + DEG_UP) * rho,
                 F(2, 3))
    incoming = DEG_UP * rho
    position = (1 + F(15, 2) * DEG_UP) * rho
    stages = []
    for i in range(3):
        wn = rho
        wglass = cap(F(5, 4) * incoming + F(13, 8) * wn, NU - F(4, 5))
        wh = cap(F(17, 12) * incoming + F(437, 200) * normal + F(13, 24) * wn,
                 F(2))
        wchi = cap(5 * wh, F(4, 5)) if i == 0 else cap(sqrt_upper(2 * wh), F(1))
        wu = cap(wh + wchi / 3 + F(11, 8) * normal, F(2))
        wz = cap(wh / 3 + wchi + F(11, 8) * normal, 1 - DELTA[i])
        wd = cap(F(5, 4) * wh + F(13, 8) * wn, NU - F(4, 5))
        wg = cap(3 * incoming + F(23, 10) * wn, F(5, 2))
        wm = cap(F(6, 5) * normal, F(2, 3))
        wq = cap(wu / DELTA[i] + wz / DELTA[i]**2, 2 / DELTA[i])
        wa = cap(F(5, 4) / DELTA[i] *
                 (wglass + NU * wchi + ACAP[i] * (NU * wz + wd)), ACAP[i])
        wtr = cap(ACAP[i] * wg + F(5, 4) * wa, F(5, 2) * ACAP[i])
        exit_position = cap(F(12, 7) *
                            (position + (3 + ECAP[i] / 3) * wg
                             + F(5, 4) * ECAP[i] * wm), 2 * ECAP[i])
        position = cap((1 + 1 / (3 * DELTA[i])) * exit_position
                       + (GCAP[i] + ECAP[i] / 3) * wq
                       + ECAP[i] / DELTA[i] * wm + rho / DELTA[i],
                       2 * PCAP[i+1])
        stages.append({'h': wh, 'chi': wchi, 'u': wu, 'z': wz, 'd': wd,
                       'g': wg, 'q': wq, 'A': wa, 'H_transfer': wtr,
                       'position': position})
        incoming = wu
    return stages


def main():
    repo = Path(__file__).resolve().parents[1]
    checks = scalar_controls()
    budgets = []
    last = None
    for power in (4, 8, 16, 32, 64):
        rho = F(1, 10**power)
        stages = width_budget(rho)
        final = stages[-1]['position']
        if last is not None and final > last:
            raise AssertionError('Illustrative width budgets increased')
        last = final
        budgets.append({
            'rho_native': str(rho), 'horizon_seconds': '10',
            'last_momentum_width_bound': str(stages[-1]['u']),
            'workpiece_width_bound': str(final),
            'workpiece_width_decimal_for_display_only': float(final),
            'bound_below_1e_minus_5': final < F(1, 100000),
        })
    if not F(budgets[-1]['workpiece_width_bound']) < F(budgets[0]['workpiece_width_bound']):
        raise AssertionError('No eventual improvement in scalar width budgets')
    if any(width_budget(F(0))[-1].values()):
        raise AssertionError('Zero width must yield zero scalar budget')
    sources = [
        'experiments/attack_state_contraction_control.py',
        'paper/ATTACK_STATE_CONTRACTION_2026_09_17.md',
        'paper/ATTACK_PRIOR_MARGINS_2026_09_17.md',
        'paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md',
        'paper/GLOBAL_OPTICAL_MARGINS.md',
        'paper/RAY_TRANSFER_ELIMINATION.md',
    ]
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PASS', 'scalar_check_count': len(checks), 'checks': checks,
        'width_budget_zero_control': True,
        'illustrative_width_budgets': budgets,
        'scope': 'Exact scalar identities/inequalities and interval-width '
                 'budget evaluation only. No selected optical ray, '
                 'physical-vector evaluation, or archived observation. '
                 'The complete analytic theorem is not machine-verified. '
                 'Budget sizes are not runtimes or lower bounds on the '
                 'subdivision needed by a data-driven global algorithm.',
        'optical_evaluations': 0, 'inverse_decisions': 0, 'archive_records_read': 0,
        'source_sha256': {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                          for name in sources},
    }
    output = repo / 'experiments/results/attack_state_2026_09_17/state_contraction_control.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        previous = json.loads(output.read_text(encoding='utf-8'))
        if previous.get('source_sha256') != result['source_sha256']:
            raise RuntimeError('Existing evidence binds different sources; '
                               'create a deliberately versioned report.')
        print(json.dumps({'status': 'PASS', 'existing_report': str(output),
                          'source_bindings_unchanged': True}))
        return
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'report': str(output), 'checks': len(checks),
                      'width_display': [r['workpiece_width_decimal_for_display_only']
                                        for r in budgets],
                      'optical_evaluations': 0}))


if __name__ == '__main__':
    main()
