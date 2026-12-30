"""Compose direct native-feature extraction with saved uniform optical boxes.

This checks exact certificate arithmetic and polynomial sampling identities;
it neither generates nor evaluates an optical observation record.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)  # Exact512-step rational bounds exceed4300 decimal digits.
from fractions import Fraction as F
from risley_lattice.native_feature_chart import (
    native_feature_sampling_certificate,weighted_native_feature_bound,
    source_affine_feature_margin,feature_polytope_diameter,projected_feature_iteration_bound)
from risley_lattice.finite_polynomial_bridge import interval_polynomial_design,_interval_gram,_positive_ldl


def f(value):return F(value['exact']) if isinstance(value,dict) else F(value)
def encode(value):
    if isinstance(value,F):return str(value)
    raise TypeError(type(value).__name__)


def main():
    sampling=native_feature_sampling_certificate()
    assert sampling['normalized_real_four_column_gram_lower']==F(18,25)
    assert min(sampling['exact_comparison_ldl_pivots'])>0
    polynomial=[]
    for n,phase in (((F(-17,5),F(31,100),F(6,5)),(F(0),F(0),F(0))),
                    ((F(3,10),F(-4,5),F(7,2)),(F(1,20),F(-1,30),F(1,40)))):
        design=interval_polynomial_design(n,phase,1)
        for axis in (0,1):
            gm,gr=_interval_gram(design['midpoints'][axis],design['radii'][axis])
            okay,pivots=_positive_ldl(gm,gr,.72)
            assert okay
            polynomial.append(dict(frequencies=n,origin_turns=phase,axis=axis,
                                   four_column_interval_gram_pass=True,optical_record=False))
    cases=[]
    for denominator in (160,80):
        relative=f'experiments/results/constructive_turbo_2026_09_22/direct_feature_a{denominator}_final.json'
        source=ROOT/relative;cover=json.loads(source.read_text())
        assert cover['status']=='PASS' and cover['finite_partition_complete']
        assert not cover['unresolved_boxes'] and cover['all_rotor_states_covered']
        assert cover['x_y_beams_independently_covered']
        assert f(cover['extraction_gram_lower'])==F(18,25)
        recomposed=[];max_source=F(0)
        for leaf in cover['leaves']:
            rows=tuple(tuple(map(f,row)) for row in leaf['certificate']['native_remainder_feature_derivative_rows'])
            bound=weighted_native_feature_bound(rows,record_error=(F(1,100000),)*2)
            assert bound['projected_correction_contraction_certified']
            assert bound['weighted_feature_remainder_jacobian_norm_squared_upper']==f(leaf['certificate']['squared_contraction_upper'])
            recomposed.append(bound)
            for axis in leaf['axis_boxes']:
                max_source=max(max_source,f(axis['physical_derivative_remainder'][3]))
        q=max(v['weighted_feature_remainder_jacobian_norm_upper'] for v in recomposed)
        noise=recomposed[0]['weighted_extracted_input_error_upper']
        diameter=feature_polytope_diameter(F(1,denominator))
        iteration=projected_feature_iteration_bound(q,diameter['weighted_feature_polytope_diameter_upper'],512,
                     per_update_error=F(1,10**12),compatible_input_error=noise)
        assert iteration['distance_to_exact_projected_fixed_point_upper']<F(1,10**9)
        supplied_tail=F(5817,10**11)
        surrogate_feature_error=weighted_native_feature_bound(((0,)*5,)*2,
                                           record_error=(supplied_tail,)*2)['weighted_extracted_input_error_upper']
        surrogate_iteration=projected_feature_iteration_bound(q,diameter['weighted_feature_polytope_diameter_upper'],512,
                     per_update_error=surrogate_feature_error+F(1,10**12),compatible_input_error=noise)
        margin=source_affine_feature_margin((max_source,max_source))
        assert margin['exact_affine_source_elimination_certified']
        cases.append(dict(wedge_sine_upper=F(1,denominator),uniform_contraction_upper=q,
                    feature_noise_upper=noise,source_affine_margin=margin,feature_domain=diameter,
                    finite_iteration_bound=iteration,physical_cover=relative,
                    T8_iteration_with_explicit_supplied_tail=surrogate_iteration,
                    supplied_T8_per_axis_tail=supplied_tail,
                    physical_cover_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    geometry_leaf_count=cover['accepted_leaf_count'],
                    all_original_glass_geometry_source_and_beam_ranges_covered=True,
                    lower_native_feature_map_injective_at_fixed_free_hardware=True,
                    seven_free_hardware_variables_remain=True,
                    exact_flat_features_treated_as_measured=False,
                    optical_record_evaluations=0))
    outputs=dict(sampling=sampling,cases=cases,nonoptical_sampling_controls=polynomial,
                 current_norm='Unweighted Euclidean; general weights API denotes coordinate scales',
                 projection_quadratic_weight_conversion='projector_weight[j]=1/feature_scale[j]^2',
                 full_record_compatibility_solved=False,global_hardware_uniqueness_claimed=False,
                 frontend_rotor_execution_or_optical_iterations_run=False,optical_record_evaluations=0)
    names=('risley_lattice/native_feature_chart.py','experiments/native_feature_chart_control.py')
    outputs['source_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}
    target=ROOT/'experiments/results/constructive_turbo_2026_09_22/native_feature_chart.json'
    target.write_text(json.dumps(outputs,indent=2,default=encode)+'\n')
    print('PASS: exact broad real-feature Gram .72; complete full-hardware contraction covers composed')
    for case in cases:
        print('Amax',case['wedge_sine_upper'],'q',float(case['uniform_contraction_upper']),
              '512-step error',float(case['finite_iteration_bound']['distance_to_exact_projected_fixed_point_upper']),
              'feature error from compatible truth ateta1e-5',float(case['finite_iteration_bound']['distance_to_compatible_feature_tuple_upper']))


if __name__=='__main__':main()
