"""Exact correlated-projector controls; no optical records or recovery trials."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risley_lattice.constructive_noise_release import (
    CHEBYSHEV, POWERS4, chebyshev_to_selected_monomials,
    correlated_noise_gains, correlated_shape_bound, propose_correlated_left_inverse)
from risley_lattice.constructive_rotor_tolerances import structural_certificate
from risley_lattice.constructive_tail_bounds import optical_taylor_tail_box
from risley_lattice.certify_physical_jet import certify_cubic_coefficient_box, native_radius_bounds, interval_cubic_jet
from risley_lattice.constructive_tolerance_bridge import certify_fixed_rotor_shape_map
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.physical_jet import CUBIC_POWERS


def main():
    # The Fourier-label orthogonality is exact and phase independent.
    structure = structural_certificate()
    assert len(structure['distinct_bins']) == 129
    B = chebyshev_to_selected_monomials()
    assert len(B) == 20 and len(B[0]) == 35
    # Independent recurrence verifies all univariate Chebyshev coefficients.
    polynomials = [(F(1),), (F(0), F(1))]
    for degree in range(2, 7):
        current = [F(0)]*(degree+1)
        for j, a in enumerate(polynomials[-1]): current[j+1] += 2*a
        for j, a in enumerate(polynomials[-2]): current[j] -= a
        polynomials.append(tuple(current))
    assert tuple(polynomials) == CHEBYSHEV
    for p, row in zip(CUBIC_POWERS, B):
        for m, value in zip(POWERS4, row):
            if any(a > b for a, b in zip(p, m)): assert value == 0
    # A pure degree3 monomial-coefficient readout has squared Chebyshev norm32,
    # not the old squared cap64. A degree1 row also retains T3 contamination.
    C = [[F(0)]*40 for _ in range(12)]
    C[0][CUBIC_POWERS.index((3, 0, 0))] = 1
    C[1][CUBIC_POWERS.index((1, 0, 0))] = 1
    control = correlated_noise_gains(C, 1)
    assert control['exact_squared_row_norms'][0][0] == 32
    assert control['exact_squared_row_norms'][0][1] == 0
    assert control['exact_squared_row_norms'][1][0] == 28
    # Explicit cancellation:4*c100+3*c300 has no T3 channel.
    C[2][1], C[2][CUBIC_POWERS.index((3, 0, 0))] = 4, 3
    cancellation = correlated_noise_gains(C, 1)
    assert cancellation['exact_squared_row_norms'][2][0] < 16*control['exact_squared_row_norms'][1][0]+9*32
    try: correlated_noise_gains(C, 1, speed_radius=F(1, 522))
    except ValueError: pass
    else: raise AssertionError('Singular sampling neighborhood was accepted')

    source = ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    base = json.loads(source.read_text())['startup_boxes'][-1]['certificate']
    coefficient = certify_cubic_coefficient_box(base['center'], base['radii'],
                                               left_inverse=base['left_inverse_binary'])
    cases, proposals = [], []
    center_J = interval_cubic_jet(base['center'], [0.]*12)[2]
    for epsilon in (F(1,16), F(1,8), F(1,4), F(1,2)):
        old = certify_fixed_rotor_shape_map(base['center'], base['radii'],
                                          base['left_inverse_binary'], float(epsilon))
        result = correlated_shape_bound(coefficient, old['tail'], epsilon=epsilon)
        native = tuple(map(F, native_radius_bounds(base['center'], base['radii'], epsilon=float(epsilon))))
        result['native_shape_radius_upper'] = native
        result['old_contraction_upper'] = F(old['complete_shape_map_contraction_upper'])
        result['old_noise_gain_upper'] = tuple(map(F, old['preconditioned_noise_gain_upper']))
        result['noise_gain_improvement'] = tuple(a/b for a,b in zip(
            result['old_noise_gain_upper'], result['projection']['combined_noise_gains']))
        if result['contraction_certified']:
            gain = result['weighted_noise_to_shape_gain']
            accuracy_eta = F(1,1000)/(max(native)*gain)
            eta = min(accuracy_eta, result['nominal_noise_allowance']/2)
            result['native_0_001_noise_supremum'] = eta
            result['accuracy_at_noise_1e_11'] = tuple(r*gain*F(1,10**11) for r in native)
        assert result['weighted_contraction_upper'] <= result['old_contraction_upper']
        cases.append(result)
        C_new = propose_correlated_left_inverse(center_J, base['radii'], epsilon)
        coefficient_new = certify_cubic_coefficient_box(base['center'], base['radii'], left_inverse=C_new)
        proposed = correlated_shape_bound(coefficient_new, old['tail'], epsilon=epsilon)
        proposed['left_inverse_binary'] = C_new.tolist()
        proposed['native_shape_radius_upper'] = native
        if proposed['contraction_certified']:
            gain = proposed['weighted_noise_to_shape_gain']
            proposed['native_0_001_noise_supremum'] = min(F(1,1000)/(max(native)*gain), proposed['nominal_noise_allowance']/2)
        proposals.append(proposed)
    assert cases[0]['contraction_certified']
    paths = [source, ROOT/'risley_lattice/constructive_noise_release.py', Path(__file__),
             ROOT/'risley_lattice/constructive_rotor_tolerances.py',
             ROOT/'risley_lattice/certify_physical_jet.py',
             ROOT/'risley_lattice/constructive_tail_bounds.py']
    report = dict(scope='correlation-preserving local12 bound; no blind full18 closure',
                  cases=cases, independently_recertified_whitened_proposals=proposals,
                  optical_record_evaluations=0,
                  full18_release_achieved=False,
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out = ROOT/'experiments/results/constructive_release_2026_09_22/noise.json'
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print(json.dumps(dict(output=str(out), cases=[dict(
        epsilon=float(c['epsilon']), old_q=float(c['old_contraction_upper']),
        correlated_q=float(c['weighted_contraction_upper']),
        gain_improvement_min=float(min(c['noise_gain_improvement'])),
        gain_improvement_max=float(max(c['noise_gain_improvement'])),
        native_001_eta=float(c.get('native_0_001_noise_supremum', 0))) for c in cases],
        whitened_proposals=[dict(epsilon=float(c['epsilon']),q=float(c['weighted_contraction_upper']),
                                native_001_eta=float(c.get('native_0_001_noise_supremum', 0))) for c in proposals]), indent=2))


if __name__ == '__main__': main()
