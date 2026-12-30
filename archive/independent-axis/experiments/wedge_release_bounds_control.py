"""Bounded whole-box comparison of source-first wedge defect formulas."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.wedge_release_bounds import compare_source_first_bounds


def main():
    geometry = ((F(13, 10), F(1.8)),)*3+((F(50), F(200)), (F(2), F(15)))
    sine25 = DyadicContext(96).sincos_turns(F(25, 360))[0].upper
    cases = []
    for a in (F(1, 80), F(1, 40), F(1, 20), F(7, 80)):
        for index in range(8):
            beam = (sine25*index/8, sine25*(index+1)/8)
            try:
                row = compare_source_first_bounds(geometry, beam, a)
                row['physical_box_resolved'] = True
            except (ValueError, ZeroDivisionError) as exc:
                row = dict(wedge_sine_upper=a, beam_sine_box=beam,
                    physical_box_resolved=False, reason=str(exc))
            cases.append(row)
    files = [Path(__file__), ROOT/'risley_lattice/wedge_release_bounds.py',
        ROOT/'risley_lattice/direct_feature_contraction.py',
        ROOT/'risley_lattice/source_first_contraction.py',
        ROOT/'risley_lattice/physical_feature_bounds.py',
        ROOT/'risley_lattice/global_hardware_tail.py']
    result = dict(status='DIAGNOSTIC_COMPLETE', cases=cases,
        attempted_geometry_beam_boxes=len(cases), adaptive_cover_used=False,
        diagnostic_proves_no_new_global_contraction=True,
        optical_record_evaluations=0,
        hashes={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    path = ROOT/'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds.json'
    path.write_text(json.dumps(serializable(result), indent=2)+'\n')
    for a in (F(1, 80), F(1, 40), F(1, 20), F(7, 80)):
        rows = [row for row in cases if row['wedge_sine_upper'] == a]
        def worst(name):
            return max((float(row[name]['contraction_upper']) for row in rows
                if name in row and 'contraction_upper' in row[name]), default=None)
        print(str(a), 'resolved', sum(row['physical_box_resolved'] for row in rows),
              'old_q', worst('old_source_first'), 'radial_q', worst('radial_source_first'))


if __name__ == '__main__':
    main()
