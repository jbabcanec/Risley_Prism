"""Bounded full-state wrapping diagnosis, never an optical experiment.

All effective wedges range over complete intervals and both source ends
are included. These deliberately fixed hardware domains diagnose whether
hardware subdivision alone can close the proposed global slope theorem.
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
sys.set_int_max_str_digits(0)
from risley_lattice.broad_wedge_inverse import direct_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.direct_slope_contraction import direct_slope_certificate
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    a = F(7, 80)
    ctx = DyadicContext(96)
    beam = ctx.sincos_turns(F(25, 360))[0].upper
    assert ctx.sincos_turns(F(5, 360))[0].upper < a
    domains = []
    for index in (F(13, 10), F(3, 2), F(1.8)):
        for b in (F(0), beam):
            physical = direct_wedge_gain_box(((index, index),)*3,
                (100, 100), (6, 6), (b, b), a, bits=96)
            certificate = direct_slope_certificate(physical['effective_wedge_gain_intervals'],
                physical['source_gain_interval'])
            domains.append(dict(physical_interval_domain=physical,
                direct_slope_certificate=certificate))
    subdivisions = []
    for parts in (1, 2, 4):
        rows = []
        state_boxes = []
        for indices in product(range(parts), repeat=3):
            states = tuple((-a+2*a*i/parts, -a+2*a*(i+1)/parts) for i in indices)
            state_boxes.append(states)
            rows.append(direct_wedge_gain_box(((F(1.8), F(1.8)),)*3,
                (100, 100), (6, 6), (beam, beam), a, bits=96,
                effective_wedge_intervals=states))
        # A complete product partition is explicit, not inferred from a
        # selected subset. Its interval union retains every state/source.
        assert len(state_boxes) == parts**3
        assert sum((F(2*a, parts)**3 for _ in state_boxes), F(0)) == (2*a)**3
        gains = tuple((min(row['effective_wedge_gain_intervals'][i][0] for row in rows),
                       max(row['effective_wedge_gain_intervals'][i][1] for row in rows))
                      for i in range(3))
        source = (min(row['source_gain_interval'][0] for row in rows),
                  max(row['source_gain_interval'][1] for row in rows))
        certificate = direct_slope_certificate(gains, source)
        subdivisions.append(dict(state_partition_parts_per_coordinate=parts,
            exact_product_partition=state_boxes,
            all_state_and_source_boxes=rows, union_gain_intervals=gains,
            union_source_interval=source, direct_slope_certificate=certificate))
    paths = [Path(__file__), ROOT/'risley_lattice/broad_wedge_inverse.py',
        ROOT/'risley_lattice/direct_slope_contraction.py', ROOT/'risley_lattice/validated_arithmetic.py']
    report = dict(status='DIAGNOSTIC_COMPLETE', wedge_sine_upper=a,
        five_native_wedge_degrees_enclosed=True,
        fixed_hardware_full_state_domains=domains,
        high_glass_high_beam_state_partition_diagnosis=subdivisions,
        no_new_global_contraction_claim=True,
        failed_upper_bound_not_a_noninjectivity_proof=True,
        optical_record_evaluations=0, hardware_case_fitting_or_search_performed=False,
        hashes={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    path = ROOT/'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_stress.json'
    path.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print('Whole-state normalized slope q:', [float(row['direct_slope_certificate']['contraction_upper']) for row in domains])
    print('Complete 1/8/64 state-partition q:', [float(row['direct_slope_certificate']['contraction_upper']) for row in subdivisions])


if __name__ == '__main__':
    main()
