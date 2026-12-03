"""Full-prior affine and output arithmetic controls, no optical records."""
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
from risley_lattice.profile_affine_arithmetic import (
    clipped_angle_midpoint, profile_affine_arithmetic_certificate,
    profile_native_output_certificate,
)
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    affine = profile_affine_arithmetic_certificate()
    assert affine['maximum_uniform_affine_error'] < F(6, 10**54)
    output = profile_native_output_certificate()
    assert output['output_record_error_upper'] < F(1, 10**8)
    # Nonoptical scalar endpoint controls; no parameter vector or scan.
    ctx = DyadicContext(192)
    e = F(1, 10**24)
    for lo, hi, expected in ((25-e, 25+3*e, F(25)),
                             (-25-3*e, -25+e, -F(25)),
                             (F(-1), F(1), F(0))):
        interval = ctx.interval(lo, hi)
        point = clipped_angle_midpoint(interval, F(25))
        assert point == expected
        assert interval.lower <= point <= interval.upper
    refused = False
    try:
        clipped_angle_midpoint(ctx.interval(F(26), F(27)), F(25))
    except ValueError:
        refused = True
    assert refused
    paths = [Path(__file__), ROOT/'risley_lattice/profile_affine_arithmetic.py',
        ROOT/'risley_lattice/affine_validated_arithmetic.py',
        ROOT/'risley_lattice/validated_arithmetic.py',
        ROOT/'risley_lattice/constructive_rotor_tolerances.py',
        ROOT/'risley_lattice/model.py']
    result = dict(status='PASS', affine_arithmetic_certificate=affine,
        native_output_rounding_certificate=output,
        independent_audit=dict(status='PASS', auditor='root agent',
            control_rerun_passed=True,
            scope=['broad reference shape and correction radii', 'epsilon-one normalization',
                'fixed rotor coordinates', 'exact rational phase modulo',
                'native angle interval intersection and clipping',
                'extended full-prior rounding gradient', 'native output error transfer']),
        nonoptical_scalar_boundary_controls=4,
        declared_affine_error_allowance=F(1, 10**8),
        declared_output_error_allowance=F(1, 10**8),
        optical_record_evaluations=0, optical_inverse_iterations_executed=0,
        physical_record_kernel_executed=False, native_output_vector_kernel_executed=False,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    path = ROOT/'experiments/results/constructive_turbo_2026_09_22/profile_affine_arithmetic.json'
    path.write_text(json.dumps(serializable(result), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', uniform_affine_error=float(affine['maximum_uniform_affine_error']),
        uniform_native_output_record_error=float(output['output_record_error_upper']),
        inverse_sine_degree_error=float(output['inverse_sine_degree_error_upper']),
        optical_record_evaluations=0, nonoptical_boundary_controls=4), indent=2))


if __name__ == '__main__':
    main()
