"""Independent rational finite-source and gain-window controls; no optics."""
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

from risley_lattice.broad_wedge_tolerances import (
    _finite_power_upper, monotone_source_readout_bound,
    monotone_source_finite_execution, conditional_atan_inner_tolerances)
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.direct_slope_contraction import direct_slope_certificate


def scalar_controls():
    # Nonoptical nonlinear source C(z)=z+z^3/4, C'>=1 on [-1,1].
    # Rational truths and deliberately external targets exercise both
    # clipping branches, an exact midpoint tie, and finite bisection.
    def C(z):
        return z+z*z*z/4
    results = []
    for truth, target in ((F(-1), F(-2)), (F(1), F(2)), (F(0), F(0)),
                          (F(2, 7), C(F(2, 7))), (F(-3, 5), C(F(-3, 5)))):
        lo, hi, steps = F(-1), F(1), 0
        if target <= C(lo):
            returned = lo
        elif target >= C(hi):
            returned = hi
        else:
            while steps < 16:
                mid = (lo+hi)/2
                if C(mid) == target:
                    lo = hi = mid
                    break
                if C(mid) < target:
                    lo = mid
                else:
                    hi = mid
                steps += 1
            returned = (lo+hi)/2
        bound = monotone_source_finite_execution(2, 1,
            resolved_bisection_steps=16)
        assert abs(returned-truth) <= bound['scalar_source_error_upper']
        assert -1 <= returned <= 1
        results.append(dict(truth=truth, target=target, returned=returned,
            error=abs(returned-truth), source_error_upper=bound['scalar_source_error_upper']))
    # An interval containing the target may stop the comparison early.
    midpoint, truth = F(1, 4), F(2, 7)
    e = abs(C(truth)-C(midpoint))
    tie = monotone_source_finite_execution(2, 1,
        resolved_bisection_steps=16, unresolved_value_enclosure_width=e)
    assert abs(midpoint-truth) <= tie['scalar_source_error_upper']
    return dict(nonlinear_polynomial_controls=results, unresolved_midpoint=tie,
        source_polynomial_is_not_an_optical_forward_model=True)


def main():
    source = (F(3, 4), F(5, 4))
    rows = []
    for ratio in (F(2), F(5, 2), F(3)):
        proof = direct_slope_certificate(((1, ratio),)*3, source,
                                         source_affine=False)
        r = (ratio-1)/(ratio+1)
        independent_q2 = 2*3*F(211, 400)*r*r/(F(18, 25)-F(1, 4)**2)
        assert proof['squared_contraction_upper'] == independent_q2
        assert proof['contraction_certified'] == (ratio < 3)
        assert not proof['exact_affine_source_division_available']
        rows.append(proof)
    x = rows[0]
    y = direct_slope_certificate(((2, 4), (3, 6), (5, 10)), source,
                                source_affine=False)
    readout = monotone_source_readout_bound(y,
        axis_to_recovered_center_ratios=(2, 3, 5))
    assert readout['source_wedge_lipschitz_upper'] > x['clipped_source_wedge_Lipschitz_upper']
    centers = ((F(3, 2), F(3, 2)),)*3
    finite = conditional_atan_inner_tolerances(x, y, centers, (100, 100), F(7, 80),
        y_to_x_center_ratio_bounds=(2, 3, 5), iterations=128)
    assert finite['native_source_y_error_upper'] > finite['native_source_x_error_upper']
    assert finite['native_wedge_sine_vector_error_upper'] < F(1, 10**5)
    # Uniform coordinate changes: multiplying response, source and centers
    # by compatible units leaves q unchanged. Physical x centers must be
    # supplied explicitly after analytic glass preconditioning.
    scaled = direct_slope_certificate(((7, 14),)*3, (F(21, 4), F(35, 4)), source_affine=False)
    assert scaled['squared_contraction_upper'] == x['squared_contraction_upper']
    assert scaled['joint_source_eliminated_data_gain_squared_upper'] == x['joint_source_eliminated_data_gain_squared_upper']
    for q, exponent in ((F(9, 10), 0), (F(9, 10), 128), (F(199, 200), 8192)):
        actual, upper = q**exponent, _finite_power_upper(q, exponent)
        assert actual <= upper and upper-actual < F(1, 10**32)
    no_noise = conditional_atan_inner_tolerances(x, y, centers, (100, 100), F(7, 80),
        y_to_x_center_ratio_bounds=(2, 3, 5), iterations=128,
        native_x_RMS_error=0, native_y_RMS_error=0,
        feasible_wedge_update_error=0, final_normalized_source_execution_error=0)
    assert no_noise['native_wedge_sine_vector_error_upper'] < finite['native_wedge_sine_vector_error_upper']
    paths = [Path(__file__), ROOT/'risley_lattice/broad_wedge_tolerances.py',
        ROOT/'risley_lattice/direct_slope_contraction.py',
        ROOT/'risley_lattice/validated_arithmetic.py']
    result = dict(status='PASS', abstract_slope_window_controls=rows,
        nonlinear_scalar_controls=scalar_controls(),
        abstract_finite_error_control=finite,
        coordinate_scale_control=True, outward_finite_power_controls=True,
        physical_angle_range_not_inferred_from_abstract_windows=True,
        actual_physical_iteration_executed=False, optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_tolerances.json'
    output.write_text(json.dumps(serializable(result), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', abstract_q=float(x['contraction_upper']),
        nonlinear_source_controls=6, optical_record_evaluations=0)))


if __name__ == '__main__':
    main()
