"""Whole-box Taylor controls; no optical observations or inverse fits."""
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
from risley_lattice.profile_affine_remainder import (
    broad_profile_affine_remainder, uniform_shape_affine_remainder)
from risley_lattice.global_hardware_tail import broad_hardware_box
from risley_lattice.validated_arithmetic import DyadicContext, _FormalSeries
from risley_lattice.constructive_error_budget import serializable


def main():
    I = DyadicContext(128).interval
    # A nonoptical polynomial checks the directional coefficient and its
    # factorial: (2+3t)^2 (5-2t) has t^2 coefficient 21, not 42.
    x = _FormalSeries([I(2), I(3), I(0)])
    y = _FormalSeries([I(5), I(-2), I(0)])
    value = x*x*y
    assert value.coefficients[2].lower == value.coefficients[2].upper == 21
    # Reciprocal and radical controls have exact rational second terms.
    reciprocal = 1/_FormalSeries([I(2), I(1), I(0)])
    radical = _FormalSeries([I(4), I(2), I(0)]).sqrt()
    assert reciprocal.coefficients[2].lower <= F(1, 8) <= reciprocal.coefficients[2].upper
    assert radical.coefficients[2].lower <= -F(1, 16) <= radical.coefficients[2].upper
    broad = broad_profile_affine_remainder()
    assert broad['maximum_affine_remainder_upper'] < F(22417, 10**11)
    assert broad['minimum_physical_margin'] > F(76, 100)
    shape = broad_hardware_box()
    zero = uniform_shape_affine_remainder(shape, [0]*12)
    assert zero['maximum_affine_remainder_upper'] == 0
    # The exact model is affine in the sources, even over the entire box.
    source_radii = [0]*12
    source_radii[8] = source_radii[9] = F(1, 10)
    source_only = uniform_shape_affine_remainder(shape, source_radii)
    assert source_only['maximum_affine_remainder_upper'] == 0
    # This is a conditional arithmetic composition, not a fitted record.
    eta, gap = F(1, 10**5), F(1, 10**8)
    conditional_output = eta + 2*broad['maximum_affine_remainder_upper'] + gap
    assert conditional_output < F(104584, 10**10)
    paths = [Path(__file__), ROOT/'risley_lattice/profile_affine_remainder.py',
             ROOT/'risley_lattice/global_hardware_tail.py',
             ROOT/'risley_lattice/validated_arithmetic.py']
    report = dict(
        status='PASS', broad_profile_affine_remainder=broad,
        exact_polynomial_factorial_control=True,
        reciprocal_and_radical_coefficient_controls=True,
        zero_direction_remainder=zero['maximum_affine_remainder_upper'],
        source_only_remainder=source_only['maximum_affine_remainder_upper'],
        conditional_input_error=eta, conditional_affine_gap=gap,
        conditional_output_bound=conditional_output,
        requires_data_localization_and_certified_affine_fit=True,
        optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/profile_affine_remainder.json'
    output.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print(json.dumps(dict(status='PASS',
        affine_remainder=float(broad['maximum_affine_remainder_upper']),
        minimum_physical_margin=float(broad['minimum_physical_margin']),
        conditional_output_bound=float(conditional_output),
        optical_record_evaluations=0)))


if __name__ == '__main__':
    main()
