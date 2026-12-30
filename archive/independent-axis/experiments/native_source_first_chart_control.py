"""Compose saved source-first cover with finite native-feature bounds.

Only exact certificate arithmetic is used. No optical observation or
physical inverse iteration is generated or evaluated.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.set_int_max_str_digits(0)
from fractions import Fraction as F
from risley_lattice.native_source_first_chart import source_first_finite_certificate


def rational(value):
    return F(value['exact']) if isinstance(value, dict) else F(value)


def encode(value):
    if isinstance(value, F):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    relative = 'experiments/results/constructive_turbo_2026_09_22/source_first_contraction.json'
    source = ROOT/relative
    cover = json.loads(source.read_text())
    assert cover['status'] == 'PASS'
    for name, digest in cover['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    cases = []
    for saved in cover['cases']:
        assert saved['complete_physical_prior_and_independent_beams_covered']
        a = rational(saved['wedge_sine_upper'])
        q = rational(saved['contraction_upper'])
        B = rational(saved['global_DC_target_to_linear_gain'])
        m = rational(saved['source_coefficient_lower'])
        assert 0 <= q < F(81, 100) and m > F(997, 1000)
        common = source_first_finite_certificate(a, F(81, 100), B,
            per_update_error=F(1, 10**12), compatible_native_X_error=F(1, 100000))
        sharper = source_first_finite_certificate(a, q, B,
            per_update_error=F(1, 10**12), compatible_native_X_error=F(1, 100000))
        assert common['finite_iteration']['distance_to_exact_projected_fixed_point_upper'] < F(304, 10**13)
        assert common['compatible_native_wedge_angle_vector_error_upper_degrees'] < F(411, 10**6)
        assert sharper['finite_iteration']['distance_to_compatible_feature_tuple_upper'] < F(85, 10**6)
        cases.append(dict(
            wedge_sine_upper=a, physical_contraction_upper=q,
            physical_source_coefficient_lower=m, source_target_transfer_upper=B,
            common_q81_finite_certificate=common,
            sharper_saved_q_finite_certificate=sharper,
            physical_axis_boxes_aggregated=saved['axis_bounds_aggregated'],
            same_fixed_free_hardware_required_for_compatible_error=True,
            same_candidate_rotors_required=True,
            optical_record_evaluations=0,
        ))
    names = ('risley_lattice/native_source_first_chart.py',
             'experiments/native_source_first_chart_control.py',
             'risley_lattice/native_feature_chart.py')
    result = dict(status='PASS', cases=cases,
        physical_cover=relative,
        physical_cover_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names},
        source_first_map_is_distinct_from_five_feature_projection=True,
        full_record_compatibility_solved=False,
        remaining_hardware_or_rotors_recovered=False,
        optical_record_evaluations=0,
        optical_inverse_iterations_executed=0,
    )
    target = ROOT/'experiments/results/constructive_turbo_2026_09_22/native_source_first_chart.json'
    target.write_text(json.dumps(result, indent=2, default=encode)+'\n')
    print('PASS: source-first finite 128-step and joint X-data perturbation bounds')
    for case in cases:
        finite = case['sharper_saved_q_finite_certificate']['finite_iteration']
        print('Amax', case['wedge_sine_upper'],
              'q', float(case['physical_contraction_upper']),
              '128-step error', float(finite['distance_to_exact_projected_fixed_point_upper']),
              'scaled wedge error from compatible truth at eta1e-5',
              float(finite['distance_to_compatible_feature_tuple_upper']),
              'native wedge degrees', float(case['sharper_saved_q_finite_certificate'][
                  'compatible_native_wedge_angle_vector_error_upper_degrees']))


if __name__ == '__main__':
    main()
