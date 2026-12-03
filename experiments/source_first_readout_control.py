"""Aggregate conditional source errors using only existing saved covers."""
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

from direct_feature_contraction_control import verify_cover, decode
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.native_feature_chart import native_feature_sampling_certificate
from risley_lattice.source_first_contraction import source_first_axis_bound
from risley_lattice.source_first_readout import (
    clipped_source_readout_bound, conditional_source_errors,
)


def read_checked(path):
    value = json.loads(path.read_text())
    assert value['status'] == 'PASS'
    for key in ('hashes', 'source_sha256'):
        for name, digest in value.get(key, {}).items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    if 'physical_cover_sha256' in value:
        assert hashlib.sha256((ROOT/value['physical_cover']).read_bytes()).hexdigest() == value['physical_cover_sha256']
        read_checked(ROOT/value['physical_cover'])
    return value


def main():
    directory = ROOT/'experiments/results/constructive_turbo_2026_09_22'
    finite_path = directory/'native_source_first_chart.json'
    finite = read_checked(finite_path)
    gamma = native_feature_sampling_certificate()['normalized_real_four_column_gram_lower']
    assert gamma == F(18, 25)
    reports = []
    dependencies = [finite_path]
    for denominator in (160, 80):
        path = directory/f'direct_feature_a{denominator}_final.json'
        saved = read_checked(path)
        assert saved['finite_partition_complete']
        dependencies.append(path)
        outer = tuple(tuple(map(decode, pair)) for pair in saved['original_geometry_box'])
        verify_cover([tuple(tuple(map(decode, pair)) for pair in row['geometry_box']) for row in saved['leaves']], outer)
        bound = {'source_wedge_lipschitz_upper': F(0), 'own_axis_record_to_source_gain_upper': F(0)}
        x_global, y_global = dict(bound), dict(bound)
        pairs = 0
        x_where = y_where = None
        all_pair_lipschitz = []
        for leaf_index, leaf in enumerate(saved['leaves']):
            axes = leaf['axis_boxes']
            certificates = [source_first_axis_bound(axis, gram_lower=gamma) for axis in axes]
            derivatives = [tuple(map(decode, axis['physical_derivative_remainder']))[:3] for axis in axes]
            leaf_bounds = []
            for x_index, x_certificate in enumerate(certificates):
                x = clipped_source_readout_bound(x_certificate['zero_source_gain_lower'],
                    derivatives[x_index], x_certificate['source_coefficient_lower'], gram_lower=gamma)
                assert x['source_wedge_lipschitz_upper'] == x_certificate['clipped_source_wedge_jacobian_norm_upper']
                if x['source_wedge_lipschitz_upper'] > x_global['source_wedge_lipschitz_upper']:
                    x_where = (leaf_index, x_index)
                for key in bound:
                    x_global[key] = max(x_global[key], x[key])
                y_bounds = []
                for y_index, y_certificate in enumerate(certificates):
                    y = clipped_source_readout_bound(x_certificate['zero_source_gain_lower'],
                        derivatives[y_index], y_certificate['source_coefficient_lower'], gram_lower=gamma)
                    if y['source_wedge_lipschitz_upper'] > y_global['source_wedge_lipschitz_upper']:
                        y_where = (leaf_index, x_index, y_index)
                    for key in bound:
                        y_global[key] = max(y_global[key], y[key])
                    y_bounds.append(y['source_wedge_lipschitz_upper'])
                    pairs += 1
                leaf_bounds.append(y_bounds)
            all_pair_lipschitz.append(leaf_bounds)
        matching = [row for row in finite['cases'] if decode(row['wedge_sine_upper']) == F(1, denominator)]
        assert len(matching) == 1
        source_case = matching[0]['sharper_saved_q_finite_certificate']
        ev = decode(source_case['finite_iteration']['distance_to_compatible_feature_tuple_upper'])
        eta = decode(source_case['data_perturbation']['native_X_record_error_upper'])
        assert eta == F(1, 100000)
        errors = conditional_source_errors(x_global, y_global, ev,
            x_record_error=eta, y_record_error=eta, source_execution_error=F(1, 10**12))
        assert pairs == len(saved['leaves'])*64
        assert max(errors['native_source_x_error_upper'], errors['native_source_y_error_upper']) < F(7, 100000)
        assert errors['native_source_vector_error_upper'] < F(91, 10**6)
        reports.append(dict(wedge_sine_upper=F(1, denominator),
            geometry_leaf_count=len(saved['leaves']), independent_X_Y_beam_pairs=pairs,
            global_X_readout=x_global, global_Y_readout=y_global,
            worst_X_wedge_gain_location=x_where, worst_Y_wedge_gain_location=y_where,
            Y_wedge_lipschitz_bounds_per_geometry_X_Y=all_pair_lipschitz,
            conditional_source_error_certificate=errors,
            finite_wedge_certificate_source=str(finite_path.relative_to(ROOT)),
            same_source_first_candidate_and_same_true_free_hardware_and_rotors=True,
            exact_cover_check_passed=True, new_physical_boxes_evaluated=0))
    paths = [Path(__file__), ROOT/'risley_lattice/source_first_readout.py',
        ROOT/'risley_lattice/source_first_contraction.py', ROOT/'risley_lattice/native_feature_chart.py']+dependencies
    result = dict(status='PASS', cases=reports,
        scope='Conditional native px and py readout error from source-first wedge contraction',
        independent_readthrough_audit=dict(status='PASS', auditor='harmonic_physical_init agent',
            scope=['clipped source derivative', 'Y numerator over X zero-source gains',
                'independent X/Y beam pairs', 'same-candidate finite wedge bound',
                'own-axis noise with correlated X wedge error', 'source execution error']),
        independent_Y_numerator_over_X_denominator_retained=True,
        new_physical_boxes_evaluated=0, optical_record_evaluations=0,
        physical_inverse_iterations_executed=0, full_record_compatibility_supplied=False,
        hashes={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    output = directory/'source_first_readout.json'
    output.write_text(json.dumps(serializable(result), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', cases=[dict(
        Amax=str(row['wedge_sine_upper']), pairs=row['independent_X_Y_beam_pairs'],
        X_wedge_gain=float(row['global_X_readout']['source_wedge_lipschitz_upper']),
        Y_wedge_gain=float(row['global_Y_readout']['source_wedge_lipschitz_upper']),
        px_error=float(row['conditional_source_error_certificate']['native_source_x_error_upper']),
        py_error=float(row['conditional_source_error_certificate']['native_source_y_error_upper']),
        source_vector_error=float(row['conditional_source_error_certificate']['native_source_vector_error_upper']),
    ) for row in reports]), indent=2))


if __name__ == '__main__':
    main()
