"""Exact noise thresholds from the unchanged October 12 interval certificate.

No optical derivatives are recomputed and no domain is reduced. The clipped
corrector projects each iterate onto the ORIGINAL normalized cube. Its fixed
point equals the unclipped corrector's fixed point up to the resolvent bound.
All arithmetic used for decisions below is exact rational arithmetic.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1]/'continuation_2026_10_12'/'curvature_certificate'
SCALE = Q(1, 1000)


def dyadic(x):
    return Q.from_float(float(x))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decimal_bound(x, digits=22, upper=False):
    scale = 10**digits
    integer = (x.numerator*scale)//x.denominator
    if upper and Q(integer, scale) < x:
        integer += 1
    return f'{integer//scale}.{integer%scale:0{digits}d}'


def solve_exact(A, b):
    n = len(b)
    rows = [row[:]+[x] for row, x in zip(A, b)]
    for j in range(n):
        pivot = next(i for i in range(j, n) if rows[i][j])
        rows[j], rows[pivot] = rows[pivot], rows[j]
        divisor = rows[j][j]
        rows[j] = [x/divisor for x in rows[j]]
        for i in range(n):
            if i != j:
                multiple = rows[i][j]
                rows[i] = [x-multiple*y for x, y in zip(rows[i], rows[j])]
    result = [row[-1] for row in rows]
    assert all(sum(A[i][j]*result[j] for j in range(n)) == b[i] for i in range(n))
    return result


def derive():
    path = LOCAL/'passed_certificate.json'
    data = json.loads(path.read_text())
    assert data['passes'] and data['scale_exact'] == '1/1000'
    assert data['eta_exact'] == '1/100000000'
    assert data['contraction_weights_change_domain'] is False
    for name, expected in data['input_sha256'].items():
        assert digest(LOCAL/name) == expected, name
    C = np.load(LOCAL/data['projection_file'])[data['projection_key']]
    assert C.shape == (18, 400) and np.isfinite(C).all()
    L = [sum(abs(dyadic(x)) for x in row) for row in C]
    K = [[dyadic(x) for x in row] for row in data['derivative_majorant']]
    w = [dyadic(x) for x in data['weights']]
    q = dyadic(data['q_upper'])
    assert all(x > 0 for x in w) and 0 <= q < 1
    assert all(x >= 0 for row in K for x in row)
    assert all(sum(K[i][j]*w[j] for j in range(18)) <= q*w[i] for i in range(18))
    parts = ['Z', 'quadratic_image', 'cubic_image', 'quartic_image', 'tail_image']
    a = [sum(dyadic(data[k][i]) for k in parts) for i in range(18)]
    assert all(0 <= x < 1 for x in a) and all(x > 0 for x in L)
    direct_rows = [(1-a[i])/L[i] for i in range(18)]
    direct_index = min(range(18), key=direct_rows.__getitem__)
    direct = direct_rows[direct_index]
    assert all(a[i]+direct*L[i] <= 1 for i in range(18))
    A = [[Q(i == j)-K[i][j] for j in range(18)] for i in range(18)]
    M = solve_exact(A, L)
    assert all(x > 0 for x in M)
    maximum_index = max(range(18), key=M.__getitem__)
    clipped = 1/M[maximum_index]
    assert all(clipped*x <= 1 for x in M)
    examples = []
    for eta in map(Q, ['0.00000001', '0.00000003', '0.000000075',
                       '0.0000001', '0.000001', '0.0001']):
        passes = eta <= clipped
        examples.append({
            'eta_exact': str(eta),
            'direct_selfmap_passes': eta <= direct,
            'clipped_corrector_passes': passes,
            'native_uncertainty_upper_exact': [str(SCALE*eta*x) for x in M] if passes else None,
            'maximum_native_uncertainty_decimal_up': decimal_bound(SCALE*eta*max(M), upper=True) if passes else None,
            'failed_test_means_impossible': False,
        })
    return {
        'schema': 'unchanged-box-hard-noise-threshold-v1',
        'passed': True,
        'model': 'Exact coupled vector Snell; original 200 ideal k/20 samples',
        'record': 'Exact nominal y0=F(theta0), same October 12 witness',
        'domain': 'theta0+(1/1000)*[-1,1]^18, unchanged',
        'new_optical_evaluations': 0,
        'source_certificate_sha256': digest(path),
        'source_input_hashes_replayed': data['input_sha256'],
        'source_code_sha256': digest(Path(__file__)),
        'coordinate_order': data['coordinate_order'],
        'noise_amplification_L_exact': list(map(str, L)),
        'zero_noise_selfmap_upper_exact': list(map(str, a)),
        'q_upper_exact': str(q),
        'direct_original_corrector': {
            'eta_max_exact_for_saved_scalar_bounds': str(direct),
            'eta_decimal_down': decimal_bound(direct),
            'eta_decimal_up': decimal_bound(direct, upper=True),
            'limiting_coordinate': data['coordinate_order'][direct_index],
            'endpoint_included': True,
            'interpretation': 'Largest eta satisfying these fixed projected Taylor self-map bounds, not the actual maximum tolerated by the inverse.',
        },
        'clipped_same_box_corrector': {
            'definition': 'T_h(x)=clip(x+C[y0+h-f(x)], -1, 1) coordinatewise on the ORIGINAL B',
            'eta_max_exact_for_saved_resolvent_bound': str(clipped),
            'eta_decimal_down': decimal_bound(clipped),
            'eta_decimal_up': decimal_bound(clipped, upper=True),
            'limiting_coordinate': data['coordinate_order'][maximum_index],
            'endpoint_included_by_continuity': True,
            'safe_simple_eta_exact': '3/40000000',
            'safe_simple_eta_passes': Q(3,40000000) < clipped,
            'M_exact': list(map(str, M)),
            'M_decimal_up': [decimal_bound(x, 12, upper=True) for x in M],
            'proof': 'Clipping is nonexpansive in the saved weighted infinity norm. T is a contraction of the original B for every h. Its fixed point obeys |x|<=eta L+K|x| and thus |x|<=eta M. Below the stated threshold all coordinates are interior, hence the fixed point is unclipped. The endpoint follows by continuous dependence as h is approached by t*h, t<1.',
        },
        'noise_examples': examples,
        'compatibility': 'All points x in B with ||f(x)-y0||inf<=eta satisfy |x|<=eta M. Arbitrary perturbed records can lack a full-data physical fit; the projected fixed point alone is not such a fit.',
        'different_record': 'For slabs around a reported record y other than y0, include ||y-y0||inf as well as the slab radius before using nominal-centered bounds. Do not conflate these allowances.',
        'measurement_units': 'Native model length units; no physical millimetre conversion specified.',
        'global_exclusion': False,
        'arithmetic_scope': 'Exact rational deductions from prior validated optical derivative bounds; no new formalization of the optical compiler.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    data = derive()
    path = HERE/'tolerance_certificate.json'
    if args.verify:
        assert data == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(data, indent=2)+'\n')
    print('PASS: original box, exact self-map and clipped-map noise thresholds.')
    for name in ['direct_original_corrector', 'clipped_same_box_corrector']:
        print(name, data[name]['eta_decimal_down'], data[name]['limiting_coordinate'])


if __name__ == '__main__':
    main()
