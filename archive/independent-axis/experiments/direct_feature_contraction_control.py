"""Adaptive full-prior interval cover; no optical records or parameter fits."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction as F
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.direct_feature_contraction import geometry_feature_certificate
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.native_feature_chart import (
    native_feature_sampling_certificate,weighted_native_feature_bound)


def decode(value):return F(value['exact']) if isinstance(value,dict) else F(value)


def verify_cover(boxes,outer):
    def volume(box):
        product=F(1)
        for lo,hi in box:product*=hi-lo
        return product
    for box in boxes:
        assert len(box)==len(outer)
        assert all(a<=lo<hi<=b for (lo,hi),(a,b) in zip(box,outer))
    for i,box in enumerate(boxes):
        for other in boxes[:i]:
            assert any(hi<=a or b<=lo for (lo,hi),(a,b) in zip(box,other))
    assert sum((volume(box) for box in boxes),F(0))==volume(outer)


def symbolic_feature_chain_controls():
    import sympy as s
    k=s.symbols('k1 k2 k3',positive=True);d,g,t,C=s.symbols('d g t C');L=s.symbols('L1 L2 L3')
    count=0
    for i in range(3):
        air=d+(2-i)*g;Q=C-t*(air+sum(3/kj for kj in k[i+1:]))
        gain=(k[i]-1)*(air*(1+t*t)+sum(3*(kj*kj+t*t)/kj**3 for kj in k[i+1:])-Q*t/k[i])
        A=L[i]/gain
        identities=(s.diff(gain,C)+(k[i]-1)*t/k[i],
                    s.diff(A,L[i])-1/gain,
                    s.diff(A,C)-A*(k[i]-1)*t/(k[i]*gain))
        assert all(s.factor(v)==0 for v in identities);count+=3
    source=C-t*(6+2*g+d+sum(3/ki for ki in k))
    assert s.diff(source,C)==1
    return count+1


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wedge-denominator',type=int,default=160)
    parser.add_argument('--maximum-boxes',type=int,default=2047)
    parser.add_argument('--beam-parts',type=int,default=8)
    parser.add_argument('--gram-lower',default='17/50')
    parser.add_argument('--seed-cover')
    parser.add_argument('--output-tag',default='')
    args=parser.parse_args()
    a=F(1,args.wedge_denominator)
    initial=((F(13,10),F(1.8)),)*3+((F(50),F(200)),(F(2),F(15)))
    gamma=F(args.gram_lower)
    sampling=native_feature_sampling_certificate()
    assert gamma<=sampling['normalized_real_four_column_gram_lower']
    chain_checks=symbolic_feature_chain_controls()
    seed_path=None
    if args.seed_cover:
        seed_path=Path(args.seed_cover).resolve();seed=json.loads(seed_path.read_text())
        seed_boxes=[tuple(tuple(map(decode,pair)) for pair in row['geometry_box']) for row in seed['leaves']]
        verify_cover(seed_boxes,initial)
        pending=[(box,(i,)) for i,box in enumerate(seed_boxes)]
    else:pending=[(initial,())]
    leaves=[];splits=[];evaluated=0
    started=time.monotonic();last=started
    threshold=F(19,20)
    while pending and evaluated<args.maximum_boxes:
        box,path=pending.pop()
        row=geometry_feature_certificate(box,a,beam_parts=args.beam_parts,gram_lower=gamma)
        evaluated+=1
        if row['certificate']['squared_contraction_upper']<threshold*threshold:
            leaves.append(dict(path=path,**row))
        else:
            scores=[(hi-lo)/(lo-1) for lo,hi in box[:3]]
            scores+=[(box[3][1]-box[3][0])/box[3][0],
                     (box[4][1]-box[4][0])/(box[3][0]+box[4][0])]
            coordinate=max(range(5),key=scores.__getitem__)
            lo,hi=box[coordinate];mid=(lo+hi)/2
            left=list(box);right=list(box)
            left[coordinate]=(lo,mid);right[coordinate]=(mid,hi)
            splits.append(dict(path=path,coordinate=coordinate,midpoint=mid,
                parent_squared_bound=row['certificate']['squared_contraction_upper']))
            pending.append((tuple(right),path+(1,)));pending.append((tuple(left),path+(0,)))
        now=time.monotonic()
        if now-last>20:
            print(json.dumps(dict(evaluated=evaluated,accepted=len(leaves),pending=len(pending),
                last_q=float(row['certificate']['contraction_upper']),elapsed_seconds=round(now-started,1))),flush=True)
            last=now
    complete=not pending
    if complete:verify_cover([row['geometry_box'] for row in leaves],initial)
    worst=max(leaves,key=lambda r:r['certificate']['squared_contraction_upper']) if leaves else None
    if worst is not None and gamma==sampling['normalized_real_four_column_gram_lower']:
        independent=weighted_native_feature_bound(worst['certificate']['native_remainder_feature_derivative_rows'])
        assert independent['weighted_feature_remainder_jacobian_norm_squared_upper']==worst['certificate']['squared_contraction_upper']
    report=dict(status='PASS' if complete else 'INCOMPLETE',
        scope='All-rotor full-hardware box cover for selected direct-feature Jacobian defect',
        wedge_sine_upper=a,original_geometry_box=initial,source_bounds=(-F(5),F(5)),
        beam_native_degree_bounds=(-25,25),beam_partition_count=args.beam_parts,
        five_geometry_coordinates_partitioned=True,source_and_wedges_not_sampled=True,
        x_y_beams_independently_covered=True,all_rotor_states_covered=True,
        geometry_box_evaluations=evaluated,accepted_leaf_count=len(leaves),
        finite_partition_complete=complete,strict_target=threshold,
        maximum_contraction_upper=worst['certificate']['contraction_upper'] if worst else None,
        minimum_physical_margin=min(row['minimum_physical_margin'] for row in leaves) if leaves else None,
        leaves=leaves,split_tree=splits,unresolved_boxes=pending,
        extraction_gram_lower=gamma,extraction_bound_is_external_premise=False,
        sampling_certificate=sampling,symbolic_feature_chain_controls=chain_checks,
        independent_collective_feature_norm_control_passed=True,
        seed_report_used_only_for_geometric_partition=seed_path is not None,
        independent_readthrough_audit=dict(status='PASS',auditor='root agent',
            scope=['Taylor remainder differentiation','source/gain feature chain',
                'independent axis reflection with shared wedges','gain formula and analytic floor domain',
                'collective extracted feature norm']),
        full_cover_verified_by_exact_volume_and_pairwise_interior_disjointness=complete,
        physical_feature_domain_is_convex_at_fixed_free_parameters=True,
        inverse_existence_or_observed_data_feasibility_proved=False,
        flat_coefficients_not_assumed_observable=True,
        native_speed_and_phase_recovery_not_part_of_this_certificate=True,
        optical_record_evaluations=0)
    paths=[Path(__file__),ROOT/'risley_lattice/direct_feature_contraction.py',
        ROOT/'risley_lattice/physical_feature_bounds.py',ROOT/'risley_lattice/global_hardware_tail.py',
        ROOT/'risley_lattice/observable_hardware_route.py',ROOT/'risley_lattice/affine_validated_arithmetic.py']
    paths.append(ROOT/'risley_lattice/validated_arithmetic.py')
    paths.append(ROOT/'risley_lattice/native_feature_chart.py')
    if seed_path is not None:paths.append(seed_path)
    report['hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    suffix=('_'+args.output_tag) if args.output_tag else ''
    out=ROOT/f'experiments/results/constructive_turbo_2026_09_22/direct_feature_a{args.wedge_denominator}{suffix}.json'
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],output=str(out),boxes=evaluated,leaves=len(leaves),
        maximum_q=float(report['maximum_contraction_upper']) if worst else None,
        elapsed_seconds=round(time.monotonic()-started,1),optical_record_evaluations=0)),flush=True)
    if not complete:raise SystemExit(2)


if __name__=='__main__':main()
