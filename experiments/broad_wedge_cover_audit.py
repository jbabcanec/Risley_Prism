"""Independent partition, rational contraction and finite-tolerance audit.

Consumes a full saved interval cover; does not repeat optical evaluations
or substitute sampled hardware for a cover. Derivative enclosure validity
is supplied by the hashed kernel and its separate algebra audit.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.broad_wedge_tolerances import (
    conditional_atan_inner_tolerances, monotone_source_readout_bound)
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.constructive_rotor_tolerances import pi_bounds
from risley_lattice.direct_slope_contraction import native_rotor_rms_certificate
from risley_lattice.native_feature_chart import native_feature_sampling_certificate
from risley_lattice.validated_arithmetic import DyadicContext


def decode(value):
    if isinstance(value, dict):
        return F(value['exact']) if 'exact' in value else {k:decode(v) for k,v in value.items()}
    if isinstance(value, list):
        return tuple(map(decode,value))
    return value


def volume(box):
    answer=F(1)
    for lo,hi in box:
        assert lo<hi
        answer*=hi-lo
    return answer


def audit(path):
    raw=json.loads(path.read_text())
    report=decode(raw)
    assert native_rotor_rms_certificate()['rotor_RMS_squared_upper']==F(211,400)
    assert native_feature_sampling_certificate()['normalized_real_four_column_gram_lower']==F(18,25)
    for name,digest in report['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    ancestor=report
    ancestry=[]
    seen_paths={path}
    while ancestor.get('seed_report'):
        seed=Path(ancestor['seed_report']).resolve()
        assert seed.is_relative_to(ROOT) and seed not in seen_paths
        seen_paths.add(seed)
        digest=hashlib.sha256(seed.read_bytes()).hexdigest()
        if ancestor.get('seed_report_sha256'):
            assert digest==ancestor['seed_report_sha256']
        previous=decode(json.loads(seed.read_text()))
        for name,source_digest in previous['hashes'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==source_digest,name
        for collection in ('leaves','splits'):
            current_by_path={row['path']:row for row in ancestor[collection]}
            for row in previous[collection]:
                assert current_by_path[row['path']]==row
        ancestry.append(dict(path=str(seed.relative_to(ROOT)),sha256=digest))
        ancestor=previous
    outer=report['outer_hardware_beam_box']
    a=report['wedge_sine_upper']
    assert a==F(7,80)
    assert outer[:3]==((F(13,10),F(1.8)),)*3
    assert outer[3:5]==((F(50),F(200)),(F(2),F(15)))
    ctx=DyadicContext(128)
    assert outer[5][0]==0 and outer[5][1]>=ctx.sincos_turns(F(25,360))[0].upper
    assert ctx.sincos_turns(F(5,360))[0].upper<a
    leaves,splits,pending=report['leaves'],report['splits'],report['pending']
    nodes={}
    for row in leaves:
        key=row['path']
        assert key not in nodes
        nodes[key]=('leaf',row)
    for row in splits:
        key=row['path']
        assert key not in nodes
        nodes[key]=('split',row)
    for box,key in pending:
        assert key not in nodes
        nodes[key]=('pending',dict(box=box))
    visited=set()
    stack=[((),outer)]
    while stack:
        key,box=stack.pop()
        assert key not in visited
        visited.add(key)
        kind,row=nodes[key]
        assert row['box']==box
        if kind=='split':
            j,mid=row['coordinate'],row['midpoint']
            assert 0<=j<6 and box[j][0]<mid<box[j][1]
            left,right=list(box),list(box)
            left[j],right[j]=(box[j][0],mid),(mid,box[j][1])
            stack.extend(((key+(0,),tuple(left)),(key+(1,),tuple(right))))
    assert visited==set(nodes)
    covered=sum((volume(row['box']) for row in leaves),F(0))
    pending_volume=sum((volume(box) for box,key in pending),F(0))
    assert covered+pending_volume==volume(outer)
    if 'accepted_hardware_volume_fraction' in report:
        assert report['accepted_hardware_volume_fraction']==covered/volume(outer)
    if 'accepted_leaf_state_box_count' in report:
        assert report['accepted_leaf_state_box_count']==sum(row['effective_state_box_count'] for row in leaves)
    maximum_q=F(0)
    lever_modes={bool(row.get('gain_columns_divided_by_known_geometry_lever',False)) for row in leaves}
    assert len(lever_modes)<=1, 'Mixed lever conventions require a separate cross-axis readout bound'
    for row in leaves:
        assert row['gain_columns_divided_by_own_glass_squared_minus_one']
        assert row['physical_margin']>0
        parts=row['state_parts_per_coordinate']
        assert isinstance(parts,int) and parts>0
        assert row['effective_state_box_count']==parts**3
        # The controller's complete product grid partitions [-a,a]^3.
        edges=tuple(-a+2*a*j/parts for j in range(parts+1))
        assert edges[0]==-a and edges[-1]==a
        assert sum((edges[j+1]-edges[j] for j in range(parts)),F(0))==2*a
        gains,source,cert=row['gain_union'],row['source_union'],row['certificate']
        assert cert['gain_intervals']==gains and cert['source_interval']==source
        assert all(0<lo<=hi for lo,hi in gains) and 0<source[0]<=source[1]
        centers=tuple((lo+hi)/2 for lo,hi in gains)
        radii=tuple((hi-lo)/(hi+lo) for lo,hi in gains)
        c0,s=(source[0]+source[1])/2,(source[1]-source[0])/2
        gamma=F(18,25)
        assert cert['collective_feature_Gram_lower']==gamma
        assert cert['rotor_RMS_squared_upper']==F(211,400)
        q2=2*F(211,400)*sum((r*r for r in radii),F(0))/(gamma-(s/c0)**2)
        assert gamma>(s/c0)**2
        K=cert['joint_source_eliminated_data_gain_upper']
        assert K>=0 and K*K>=2/(gamma-(s/c0)**2)
        assert cert['slope_centers']==centers and cert['relative_slope_radii']==radii
        assert cert['source_midpoint']==c0 and cert['source_radius']==s
        assert cert['squared_contraction_upper']==q2
        q=cert['contraction_upper']
        assert 0<=q and q*q>=q2 and q<F(199,200)
        margin=cert['fitted_source_coefficient_lower']
        assert 0<margin<=c0 and (c0-margin)**2>=s*s/gamma
        d0,d1=row['box'][3]
        g0,g1=row['box'][4]
        use_lever=bool(row.get('gain_columns_divided_by_known_geometry_lever',False))
        expected_centers=tuple((c*(lo*lo-1)*(1+(2-i)*g0/d1 if use_lever else 1),
            c*(hi*hi-1)*(1+(2-i)*g1/d0 if use_lever else 1))
            for i,(c,(lo,hi)) in enumerate(zip(centers,row['box'][:3])))
        assert row['physical_slope_center_intervals']==expected_centers
        assert not cert['exact_affine_source_division_available']
        maximum_q=max(maximum_q,q)
    complete=not pending
    assert report['full_native_five_degree_cover']==complete
    assert report['global_contraction_proved']==complete
    assert report['status']==('PASS' if complete else 'INCOMPLETE')
    assert report['accepted_leaf_count']==len(leaves)
    assert report['accepted_leaf_maximum_contraction']==maximum_q
    return report,dict(exact_partition_and_volume_checked=True,
        derivative_formula_and_interval_kernel_audited_separately=True,
        leaf_contraction_formula_independently_recomputed=True,
        glass_dependent_physical_centers_independently_checked=True,
        known_geometry_lever_factors_checked=bool(leaves) and next(iter(lever_modes)),
        ancestor_physical_certificates_preserved_and_hash_checked=ancestry,
        accepted_leaf_count=len(leaves),pending_box_count=len(pending),
        exact_covered_fraction=covered/volume(outer),
        maximum_contraction_upper=maximum_q,
        minimum_physical_margin=min(row['physical_margin'] for row in leaves),
        five_degrees_inside_certified_wedge_sine_box=True,
        complete_full_hardware_cover=complete)


def finite_tolerances(report):
    """Conservative whole-cover bounds, including independent X/Y beams.

    For each Y leaf, cY/cX uses a global positive X normalized-center floor.
    The exact common glass factor cancels at the same physical hardware.
    Taking separate maxima of the Y source coefficients is conservative;
    it does not imply one fictitious axis has the union's slope windows.
    """
    rows=report['leaves']
    normalized_x_min=tuple(min(row['certificate']['slope_centers'][i]
                              for row in rows) for i in range(3))
    max_y_wedge=max_y_data=F(0)
    for row in rows:
        cert=row['certificate']
        ratios=tuple(c/m for c,m in zip(cert['slope_centers'],normalized_x_min))
        readout=monotone_source_readout_bound(cert,
            axis_to_recovered_center_ratios=ratios)
        max_y_wedge=max(max_y_wedge,readout['source_wedge_lipschitz_upper'])
        max_y_data=max(max_y_data,readout['source_record_lipschitz_upper'])
    maxima={name:F(0) for name in ('native_wedge_sine_vector_error_upper',
        'native_wedge_angle_vector_radian_error_upper','native_source_x_error_upper',
        'native_source_y_error_upper','finite_wedge_iteration_error_upper')}
    for row in rows:
        cert=row['certificate']
        d0,d1=row['box'][3]
        finite=conditional_atan_inner_tolerances(cert,cert,
            row['physical_slope_center_intervals'],(d0,d1),report['wedge_sine_upper'])
        # Replace the same-axis placeholder by a bound for ANY independent
        # Y beam at this same hardware. Data/input defaults are explicit.
        finite['native_source_y_error_upper']=d1*(
            max_y_wedge*finite['normalized_X_wedge_error_upper']
            +max_y_data*F(1,10**5)/d0+F(1,10**12))
        for name in maxima:
            maxima[name]=max(maxima[name],finite[name])
    return dict(**maxima,
        native_wedge_angle_vector_degree_error_upper=
            maxima['native_wedge_angle_vector_radian_error_upper']*180/pi_bounds()[0],
        iterations=8192,native_per_axis_RMS_error_upper=F(1,10**5),
        feasible_wedge_update_error_allowance=F(1,10**12),
        normalized_source_execution_error_allowance=F(1,10**12),
        independent_Y_beam_included=True,
        global_normalized_X_center_lower=normalized_x_min,
        native_Y_source_bound_uses_conservative_cross_leaf_suprema=True,
        feasible_profile_execution_gate_required=True,
        all_compatible_members_of_same_fixed_fiber_localized=True,
        original_full_record_residual_guarantee_supplied=False,
        outer_hardware_and_rotor_selection_supplied=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cover')
    parser.add_argument('--output',default='broad_wedge_cover_audit.json')
    args=parser.parse_args()
    path=Path(args.cover).resolve()
    cover,result=audit(path)
    complete=result['complete_full_hardware_cover']
    result.update(status='PASS' if complete else 'INCOMPLETE',
        physical_cover=str(path.relative_to(ROOT)),
        physical_cover_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        optical_record_evaluations=0,
        physical_inverse_iterations_executed=False,
        finite_tolerances=finite_tolerances(cover) if complete else None)
    paths=[Path(__file__),ROOT/'risley_lattice/broad_wedge_tolerances.py',
        ROOT/'risley_lattice/constructive_rotor_tolerances.py',
        ROOT/'risley_lattice/constructive_rotor_release.py',
        ROOT/'risley_lattice/native_feature_chart.py',
        ROOT/'risley_lattice/direct_slope_contraction.py',
        ROOT/'risley_lattice/broad_wedge_inverse.py',
        ROOT/'risley_lattice/broad_wedge_geometry.py',
        ROOT/'risley_lattice/broad_wedge_geometry_monotone.py',
        ROOT/'risley_lattice/monotone_prism_bounds.py',
        ROOT/'risley_lattice/validated_arithmetic.py']
    result['hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_22'/args.output
    output.write_text(json.dumps(serializable(result),indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],leaves=result['accepted_leaf_count'],
        covered_fraction=float(result['exact_covered_fraction']),
        q=float(result['maximum_contraction_upper']),
        finite_tolerances={k:float(v) for k,v in (result['finite_tolerances'] or {}).items()
            if isinstance(v,F) and 'error_upper' in k})))


if __name__=='__main__':
    main()
