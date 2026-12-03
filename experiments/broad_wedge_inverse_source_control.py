"""Bounded source-window rewrite assessment on declared derivative boxes."""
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
from risley_lattice.broad_wedge_inverse_source import sharpen_angle_source_window
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.constructive_rotor_tolerances import _sqrt_upper
from risley_lattice.validated_arithmetic import DyadicContext


def exact_identities():
    import sympy as sp
    V, R, B, T, s, q, Delta, prefix = sp.symbols('V R B T s q Delta prefix', nonzero=True)
    assert sp.cancel(V**2*(B*R/(V*T))*prefix-V*R*B/T*prefix) == 0
    assert sp.expand(V**2*(1-s*q*Delta/(V*T))*prefix-(V**2-s*q*Delta*V/T)*prefix) == 0


def q_formula(gains, source):
    gamma, rms2 = F(18, 25), F(211, 400)
    norm2 = sum((((hi-lo)/(hi+lo))**2 for lo, hi in gains), F(0))
    lo, hi = source
    c0, radius = (lo+hi)/2, (hi-lo)/2
    q2 = (2/gamma)*rms2*norm2/(1-radius*radius/(gamma*c0*c0))
    return dict(squared_upper=q2, upper=_sqrt_upper(q2))


def main():
    exact_identities()
    ctx = DyadicContext(128)
    beam, _ = ctx.sincos_turns(F(25, 360))
    a = F(7, 80)
    hardware = dict(glass_intervals=((F(1.8), F(1.8)),)*3,
        distance_interval=(100, 100), gap_interval=(6, 6),
        beam_sine_interval=(beam.lower, beam.upper), wedge_sine_upper=a)
    reports = []
    for count in (1, 2, 4):
        edges = tuple(-a+2*a*j/count for j in range(count+1))
        intervals = tuple(zip(edges[:-1], edges[1:]))
        cells = tuple(product(intervals, repeat=3))
        base_rows, quotient_rows, monotone_rows = [], [], []
        for cell in cells:
            base = direct_wedge_gain_box(**hardware, effective_wedge_intervals=cell)
            quotient = sharpen_angle_source_window(base)
            monotone = sharpen_angle_source_window(base, monotone_directions=True)
            for row in (quotient, monotone):
                lo, hi = row['refined_source_window']
                blo, bhi = base['angle_flattened_source_gain_interval']
                assert 0 < blo <= lo <= hi <= bhi
            base_rows.append(base)
            quotient_rows.append(quotient)
            monotone_rows.append(monotone)
        gains = tuple((min(row['angle_flattened_wedge_gain_intervals'][i][0] for row in base_rows),
                       max(row['angle_flattened_wedge_gain_intervals'][i][1] for row in base_rows)) for i in range(3))
        old_source = (min(row['angle_flattened_source_gain_interval'][0] for row in base_rows),
                      max(row['angle_flattened_source_gain_interval'][1] for row in base_rows))
        new_sources = tuple((min(row['refined_source_window'][0] for row in rows),
                             max(row['refined_source_window'][1] for row in rows))
                            for rows in (quotient_rows, monotone_rows))
        qs = tuple(q_formula(gains, source) for source in (old_source,)+new_sources)
        assert qs[1]['squared_upper'] <= qs[0]['squared_upper']
        assert qs[2]['squared_upper'] <= qs[0]['squared_upper']
        reports.append(dict(complete_state_cell_count=len(cells),
            unchanged_wedge_gain_union=gains, original_source_union=old_source,
            quotient_intersection_source_union=new_sources[0],
            monotone_direction_source_union=new_sources[1],
            original_q=qs[0], quotient_q=qs[1], monotone_source_only_q=qs[2],
            source_window_intersections_checked_on_every_cell=True,
            angle_position_denominator_unchanged=True))
    assert reports[1]['original_q']['upper']-reports[1]['quotient_q']['upper'] < F(1, 1000)
    assert reports[1]['original_q']['upper']-reports[1]['monotone_source_only_q']['upper'] < F(3, 1000)
    paths = [Path(__file__), ROOT/'risley_lattice/broad_wedge_inverse_source.py',
        ROOT/'risley_lattice/broad_wedge_inverse.py', ROOT/'risley_lattice/validated_arithmetic.py']
    report = dict(status='PASS', exact_final_source_identity_controls=2,
        declared_hardware_fiber=hardware, cases=reports,
        assessment='Valid but small source-only improvement; does not justify replacing an ongoing full cover',
        full_gain_recurrence_monotone_endpoint_tightening_not_tested_here=True,
        frozen_base_kernel_modified=False, original_position_certificate_retained=True,
        new_hardware_search_or_optical_recovery_executed=False,
        optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_inverse_source.json'
    output.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', cases=[dict(cells=row['complete_state_cell_count'],
        original_q=float(row['original_q']['upper']), quotient_q=float(row['quotient_q']['upper']),
        monotone_source_only_q=float(row['monotone_source_only_q']['upper'])) for row in reports],
        optical_record_evaluations=0)))


if __name__ == '__main__':
    main()
