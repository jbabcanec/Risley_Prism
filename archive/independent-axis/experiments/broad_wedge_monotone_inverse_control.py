"""Exact monotonicity additions, flat controls and complete state boxes."""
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
from risley_lattice.broad_wedge_inverse import direct_wedge_gain_box
from risley_lattice.broad_wedge_monotone_inverse import monotone_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.direct_slope_contraction import direct_slope_certificate
from risley_lattice.validated_arithmetic import DyadicContext


def identities():
    import sympy as sp
    a, s, n, q = sp.symbols('a s n q', real=True)
    B, c = sp.sqrt(n*n-a*a), sp.sqrt(1-s*s)
    qq, TT = a*c+B*s, B*c-a*s
    assert sp.simplify(sp.diff(qq, a)-TT/B) == 0
    assert sp.simplify(sp.diff(qq, s)-TT/c) == 0
    assert sp.simplify(sp.diff(qq, n)-n*s/B) == 0
    T, R = sp.sqrt(n*n-q*q), sp.sqrt(1-q*q)
    delta, unit = T-R, 1/(T+R)
    assert sp.simplify(sp.diff(delta, n)-n/T) == 0
    assert sp.simplify(sp.diff(delta, q)-q*(1/R-1/T)) == 0
    assert sp.simplify(sp.diff(unit, n)+n/(T*(T+R)**2)) == 0
    assert sp.simplify(sp.diff(unit, q)-q*(1/T+1/R)/(T+R)**2) == 0
    return 7


def main():
    identity_count = identities()
    # The earlier, running-proof kernel must remain byte-for-byte bound
    # to its existing report while this separate proposal is assessed.
    old_path = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_inverse.json'
    old_report = json.loads(old_path.read_text())
    assert old_report['status'] == 'PASS'
    for name, digest in old_report['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    d, g = F(100), F(6)
    glasses = (F(13, 10), F(3, 2), F(1.8))
    flat = ((glasses[0]-1)*(d+2*g+3/glasses[1]+3/glasses[2])/d,
            (glasses[1]-1)*(d+g+3/glasses[2])/d, glasses[2]-1)
    for normalized in (False, True):
        row = monotone_wedge_gain_box(tuple((v, v) for v in glasses), (d, d),
            (g, g), (0, 0), 0, source_interval=(0, 0), glass_gain_normalized=normalized)
        for field in ('effective_wedge_gain_intervals', 'angle_flattened_wedge_gain_intervals'):
            for interval, value, glass in zip(row[field], flat, glasses):
                target = value/(glass*glass-1) if normalized else value
                assert interval[0] <= target <= interval[1]
                assert interval[1]-interval[0] < F(1, 10**30)
        assert row['source_gain_interval'] == (1, 1)
        assert row['angle_flattened_source_gain_interval'] == (1, 1)
    C = DyadicContext(128)
    b, _ = C.sincos_turns(F(25, 360))
    a = F(7, 80)
    kwargs = dict(glass_intervals=((F(1.8), F(1.8)),)*3,
        distance_interval=(100, 100), gap_interval=(6, 6),
        beam_sine_interval=(b.lower, b.upper), wedge_sine_upper=a,
        glass_gain_normalized=True)
    comparisons = []
    for count in (1, 2):
        cells = tuple(product(tuple((-a+2*a*j/count, -a+2*a*(j+1)/count)
                                     for j in range(count)), repeat=3))
        old = [direct_wedge_gain_box(**kwargs, effective_wedge_intervals=cell) for cell in cells]
        new = [monotone_wedge_gain_box(**kwargs, effective_wedge_intervals=cell) for cell in cells]
        for original, refined in zip(old, new):
            assert refined['minimum_physical_margin'] > 0
            assert refined['positive_forward_branch_proved_at_angle_extrema']
            for field in ('effective_wedge_gain_intervals', 'angle_flattened_wedge_gain_intervals'):
                for enclosing, tighter in zip(original[field], refined[field]):
                    assert enclosing[0] <= tighter[0] <= tighter[1] <= enclosing[1]
            before, after = original['angle_flattened_source_gain_interval'], refined['angle_flattened_source_gain_interval']
            assert before[0] <= after[0] <= after[1] <= before[1]
        proofs = []
        for rows in (old, new):
            gains = tuple((min(r['angle_flattened_wedge_gain_intervals'][i][0] for r in rows),
                           max(r['angle_flattened_wedge_gain_intervals'][i][1] for r in rows)) for i in range(3))
            source = (min(r['angle_flattened_source_gain_interval'][0] for r in rows),
                      max(r['angle_flattened_source_gain_interval'][1] for r in rows))
            proofs.append(direct_slope_certificate(gains, source, source_affine=False))
        assert proofs[1]['squared_contraction_upper'] <= proofs[0]['squared_contraction_upper']
        comparisons.append(dict(complete_state_cell_count=len(cells),
            old_formula=proofs[0], monotone_formula=proofs[1],
            minimum_physical_margin=min(row['minimum_physical_margin'] for row in new)))
    assert comparisons[1]['monotone_formula']['contraction_upper'] < F(86, 100)
    paths = [Path(__file__), ROOT/'risley_lattice/broad_wedge_monotone_inverse.py',
        ROOT/'risley_lattice/broad_wedge_inverse.py', ROOT/'risley_lattice/direct_slope_contraction.py',
        ROOT/'risley_lattice/validated_arithmetic.py', old_path]
    report = dict(status='PASS', exact_monotonicity_identity_controls=identity_count,
        exact_flat_and_glass_scaling_controls=True, comparisons=comparisons,
        independent_additions_audit=dict(status='PASS', auditor='harmonic_physical_init',
            scope='endpoint index signs, T/q/R branch order, angle-extremal forward proof, fallback, Delta/unit monotonicity'),
        old_certified_kernel_unchanged=True,
        full_hardware_coverage_supplied_separately=True,
        observed_record_or_inverse_execution=False, optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_monotone_inverse.json'
    output.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', exact_identities=identity_count,
        comparisons=[dict(cells=r['complete_state_cell_count'],
            old_q=float(r['old_formula']['contraction_upper']),
            new_q=float(r['monotone_formula']['contraction_upper'])) for r in comparisons],
        optical_record_evaluations=0)))


if __name__ == '__main__':
    main()
