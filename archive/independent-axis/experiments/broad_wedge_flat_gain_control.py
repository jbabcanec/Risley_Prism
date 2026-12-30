"""Exact flat-gain identities and declared complete derivative-state boxes.

No optical observations, trajectories or inverse trials are evaluated.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.broad_wedge_flat_gain import flat_gain_wedge_box
from risley_lattice.broad_wedge_geometry_monotone import geometry_monotone_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.direct_slope_contraction import direct_slope_certificate
from risley_lattice.validated_arithmetic import DyadicContext


def identities():
    import sympy as sp
    B0, V0, T, R, c = sp.symbols('B0 V0 T R c', positive=True)
    db, dr, x = B0-T, V0-R, V0**2-R**2
    target = V0*(B0+V0)/((T+R)*c*R)
    product_ratio = (1+(db+dr)/(T+R))*(1+dr/R)*(1+(1-c*c)/(c*(1+c)))
    assert sp.factor(product_ratio-target) == 0
    E = db*V0+x*(1+T/(V0+R))+R*(T+R)*(1-c*c)/(1+c)
    assert sp.factor(1+E/((T+R)*c*R)-target) == 0
    defect = (db+dr)/(B0+V0)
    assert sp.factor((1+dr/R)/(c*(1-defect))-target) == 0
    a, a0, B, s = sp.symbols('a a0 B s', real=True)
    # q-a0 and B0-T are rationalized using their square differences.
    q = a*c+B*s
    assert sp.factor((a-a0-a*(1-c*c)/(1+c)+B*s)-(q-a0)) == 0
    assert sp.factor(((a-a0)*(a+a0)/(B0+B)+B*(1-c*c)/(1+c)+a*s)
                     - ((a*a-a0*a0)/(B0+B)+B*(1-c)+a*s)) == 0
    n, z = sp.symbols('n z', positive=True)
    gain = sp.sqrt(n*n-z*z)/sp.sqrt(1-z*z)-1
    assert sp.simplify(sp.diff(gain, n)-n/(sp.sqrt(n*n-z*z)*sp.sqrt(1-z*z))) == 0
    assert sp.simplify(sp.diff(gain, z)-z*(n*n-1)/
                       (sp.sqrt(n*n-z*z)*(1-z*z)**sp.Rational(3, 2))) == 0
    return 7


def union_certificate(rows):
    gains = tuple((min(row['angle_flattened_wedge_gain_intervals'][i][0] for row in rows),
                   max(row['angle_flattened_wedge_gain_intervals'][i][1] for row in rows))
                  for i in range(3))
    source = (min(row['angle_flattened_source_gain_interval'][0] for row in rows),
              max(row['angle_flattened_source_gain_interval'][1] for row in rows))
    result = dict(gain_intervals=gains, source_interval=source,
                  minimum_physical_margin=min(row['minimum_physical_margin'] for row in rows))
    try:
        result['contraction'] = direct_slope_certificate(gains, source, source_affine=False)
        result['status'] = 'CERTIFIED' if result['contraction']['contraction_certified'] else 'INCONCLUSIVE'
    except ValueError as exc:
        result.update(status='INCONCLUSIVE', reason=str(exc))
    return result


def main():
    exact_count = identities()
    C = DyadicContext(96)
    b, _ = C.sincos_turns(F(25, 360))
    a = F(7, 80)
    nlo, nhi = F(13, 10), F(1.8)
    broad = dict(glass_intervals=((nlo, nhi),)*3, distance_interval=(50, 200),
                 gap_interval=(2, 15), source_interval=(-5, 5), bits=96)
    flat = flat_gain_wedge_box(**broad, beam_sine_interval=(-b.upper, b.upper), wedge_sine_upper=0)
    assert flat['own_flat_normalized_angular_ratio_intervals'] == ((1, 1),)*3
    assert flat['initial_beam_gain_must_be_retained_in_cross_axis_readout']
    assert flat['gain_is_divided_by_initial_beam_angular_gain']
    assert not flat['gain_is_divided_by_own_glass_squared_minus_one']
    for lo, hi in flat['physical_flat_angular_gain_intervals']:
        assert lo <= nlo-1 and hi >= nhi-1 and lo > 0
    glasses = (nlo, F(3, 2), nhi)
    d, g = F(100), F(6)
    row = flat_gain_wedge_box(tuple((n, n) for n in glasses), (d, d), (g, g),
        (0, 0), 0, (0, 0), bits=96)
    targets = ((d+2*g+3/glasses[1]+3/glasses[2])/(d+2*g),
               (d+g+3/glasses[2])/(d+g), F(1))
    for (lo, hi), target in zip(row['angle_flattened_wedge_gain_intervals'], targets):
        assert lo <= target <= hi and hi-lo < F(1, 10**24)
    assert row['angle_flattened_source_gain_interval'] == (1, 1)
    old_report_path = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_inverse.json'
    old_report = json.loads(old_report_path.read_text())
    for name, digest in old_report['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    frozen = [ROOT/'risley_lattice/broad_wedge_geometry_monotone.py',
              ROOT/'risley_lattice/monotone_prism_bounds.py']
    frozen_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen}
    cases = [
        ('whole_hardware_low_beam_half', dict(broad, beam_sine_interval=(0, b.upper/2))),
        ('whole_hardware_high_beam_half', dict(broad, beam_sine_interval=(b.upper/2, b.upper))),
        ('declared_hard_fixed_hardware', dict(glass_intervals=((nhi, nhi),)*3,
            distance_interval=(100, 100), gap_interval=(6, 6), source_interval=(-5, 5),
            beam_sine_interval=(b.lower, b.upper), bits=96)),
        ('remaining_high_glass_high_beam_cell', dict(broad,
            glass_intervals=((nlo, nhi), (F(31, 20), nhi), (F(31, 20), nhi)),
            beam_sine_interval=(3*b.upper/4, b.upper))),
    ]
    intervals = tuple((-a+2*a*j/4, -a+2*a*(j+1)/4) for j in range(4))
    cells = tuple(product(intervals, repeat=3))
    comparisons = []
    for name, kwargs in cases:
        old, new = [], []
        for cell in cells:
            shared = dict(kwargs, wedge_sine_upper=a, effective_wedge_intervals=cell)
            before, after = geometry_monotone_wedge_gain_box(**shared), flat_gain_wedge_box(**shared)
            assert before['angle_flattened_source_gain_interval'] == after['angle_flattened_source_gain_interval']
            assert before['angle_flattening_denominator_interval'] == after['angle_flattening_denominator_interval']
            assert before['physical_margins'] == after['physical_margins']
            old.append(before)
            new.append(after)
        comparison = dict(name=name, hardware_box=kwargs, complete_effective_state_cell_count=len(cells),
            effective_wedge_sine_upper=a, old_combined=union_certificate(old), flat_gain=union_certificate(new))
        comparisons.append(comparison)
        print(json.dumps(dict(case=name, old_status=comparison['old_combined']['status'],
            flat_status=comparison['flat_gain']['status'],
            flat_q=float(comparison['flat_gain']['contraction']['contraction_upper'])
                if 'contraction' in comparison['flat_gain'] else None)), flush=True)
    assert comparisons[0]['flat_gain']['contraction']['contraction_upper'] < F(96, 100)
    assert comparisons[1]['flat_gain']['status'] == 'INCONCLUSIVE'
    assert abs(comparisons[2]['flat_gain']['contraction']['contraction_upper']-
               comparisons[2]['old_combined']['contraction']['contraction_upper']) < F(1, 10**20)
    assert comparisons[3]['flat_gain']['status'] == 'INCONCLUSIVE'
    for name, digest in frozen_hashes.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    paths = [Path(__file__), ROOT/'risley_lattice/broad_wedge_flat_gain.py',
             ROOT/'risley_lattice/direct_slope_contraction.py',
             ROOT/'risley_lattice/validated_arithmetic.py', old_report_path]+frozen
    report = dict(status='PASS', exact_identity_controls=exact_count,
        broad_hardware_flat_own_ratio_exactly_one=True,
        fixed_hardware_normal_flat_gain_control=True,
        complete_low_beam_half_single_hardware_box_certified=True,
        full_beam_hardware_coverage_supplied=False, comparisons=comparisons,
        unchanged_physical_and_source_recurrences=True,
        old_certified_kernels_unchanged=True,
        initial_beam_gain_cross_axis_ratio_must_be_retained=True,
        independent_audits=[dict(auditor='harmonic_physical_init', status='PASS',
            scope='stable identities, endpoint gain monotonicity, derivative-column scaling and geometry affinity'),
            dict(auditor='practical_bound_route', status='PASS',
            scope='stable product/additive/quotient identities, exact flat limit and physical readout scaling')],
        observed_record_or_inverse_execution=False, optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_flat_gain.json'
    output.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', exact_identity_controls=exact_count,
        complete_state_boxes=len(cases)*len(cells), optical_record_evaluations=0)))


if __name__ == '__main__':
    main()
