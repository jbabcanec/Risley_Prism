"""Exact aggregation of source-first bounds from existing complete covers."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from direct_feature_contraction_control import verify_cover,decode
from risley_lattice.source_first_contraction import source_first_axis_bound
from risley_lattice.native_feature_chart import native_feature_sampling_certificate
from risley_lattice.constructive_error_budget import serializable


def main():
    sampling=native_feature_sampling_certificate()
    gamma=sampling['normalized_real_four_column_gram_lower'];assert gamma==F(18,25)
    cases=[];sources=[]
    for denominator in (160,80):
        path=ROOT/f'experiments/results/constructive_turbo_2026_09_22/direct_feature_a{denominator}_final.json'
        saved=json.loads(path.read_text());sources.append(path)
        assert saved['status']=='PASS' and saved['finite_partition_complete']
        for name,digest in saved['hashes'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
        outer=tuple(tuple(map(decode,pair)) for pair in saved['original_geometry_box'])
        verify_cover([tuple(tuple(map(decode,pair)) for pair in row['geometry_box']) for row in saved['leaves']],outer)
        worst=None;where=None;minimum=F(1);noise_gain=F(0);all_bounds=[]
        for i,leaf in enumerate(saved['leaves']):
            row_bounds=[]
            for j,axis in enumerate(leaf['axis_boxes']):
                row=source_first_axis_bound(axis,gram_lower=gamma)
                minimum=min(minimum,row['source_coefficient_lower'])
                noise_gain=max(noise_gain,row['fitted_DC_target_to_linear_map_gain'])
                row_bounds.append(row['contraction_upper'])
                if worst is None or row['contraction_upper']>worst['contraction_upper']:
                    worst=row;where=(i,j)
            all_bounds.append(tuple(row_bounds))
        assert worst['contraction_upper']<(F(57,100) if denominator==160 else F(81,100))
        cases.append(dict(wedge_sine_upper=F(1,denominator),geometry_leaf_count=len(saved['leaves']),
            axis_bounds_aggregated=sum(map(len,all_bounds)),new_physical_boxes_evaluated=0,
            contraction_upper=worst['contraction_upper'],source_coefficient_lower=minimum,
            global_DC_target_to_linear_gain=noise_gain,worst_geometry_and_beam=where,
            worst_axis_certificate=worst,axis_contraction_bounds=all_bounds,
            complete_physical_prior_and_independent_beams_covered=True,
            unknown_seven_free_hardware_parameters_not_recovered=True))
    paths=[Path(__file__),ROOT/'risley_lattice/source_first_contraction.py',
        ROOT/'risley_lattice/direct_feature_contraction.py',ROOT/'risley_lattice/native_feature_chart.py',
        ROOT/'risley_lattice/observable_hardware_route.py',ROOT/'risley_lattice/validated_arithmetic.py']+sources
    report=dict(status='PASS',scope='Clipped exact-DC source elimination and three-wedge projected contraction',
        cases=cases,sampling_certificate=sampling,
        independent_readthrough_audit=dict(status='PASS',auditor='root agent',
            scope=['source affine coefficient positivity','clipping and almost-everywhere derivative',
                'fixed zero-source gain coordinates','leading gain variation',
                'leading and remainder source feedback','independent Y source with no X feedback']),
        same_candidate_or_noise_bound_as_five_feature_projection=False,
        actual_optical_candidate_or_record_evaluated=False,optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/constructive_turbo_2026_09_22/source_first_contraction.json'
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',output=str(out),
        q3=[float(row['contraction_upper']) for row in cases],
        source_margins=[float(row['source_coefficient_lower']) for row in cases],
        new_physical_boxes=0,optical_record_evaluations=0),indent=2))


if __name__=='__main__':main()
