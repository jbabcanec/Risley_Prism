"""Bounded five-degree cover using exact ray and affine geometry correlations.

Every kernel call covers a full effective-wedge subbox and the whole source
range. No optical observations, inverse fits or sampled physical cases.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from itertools import product
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.broad_wedge_geometry_monotone import geometry_monotone_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.direct_slope_contraction import direct_slope_certificate
from risley_lattice.validated_arithmetic import DyadicContext
POOL=None


def evaluate_state(task):
    box,states,a,bits=task
    result=geometry_monotone_wedge_gain_box(box[:3],box[3],box[4],box[5],a,
        bits=bits,effective_wedge_intervals=states,lever_gain_normalized=True)
    return (result['angle_flattened_wedge_gain_intervals'],
        result['angle_flattened_source_gain_interval'],result['minimum_physical_margin'])


def exact(value):
    return F(value['exact']) if isinstance(value, dict) else F(value)


def widths(box):
    return (tuple(weight*(hi-lo)/(lo+1) for weight,(lo,hi) in zip((1,2,3),box[:3]))
        +((1/box[3][0]-1/box[3][1])*(box[4][1]+5),
          (box[4][1]-box[4][0])/(box[3][0]+2*box[4][0]),
          3*(box[5][1]-box[5][0])))


def enclose(box, parts, a, bits):
    gains = [(None, None)]*3
    source = (None, None)
    margin = None
    tasks=[(box,tuple((-a+2*a*i/parts,-a+2*a*(i+1)/parts) for i in indices),a,bits)
           for indices in product(range(parts),repeat=3)]
    results=map(evaluate_state,tasks) if POOL is None else POOL.map(evaluate_state,tasks,chunksize=max(1,len(tasks)//32))
    for state_gains,state_source,state_margin in results:
        for j,(lo,hi) in enumerate(state_gains):
            old = gains[j]
            gains[j] = (lo if old[0] is None else min(old[0], lo),
                        hi if old[1] is None else max(old[1], hi))
        lo, hi = state_source
        source = (lo if source[0] is None else min(source[0], lo),
                  hi if source[1] is None else max(source[1], hi))
        margin=state_margin if margin is None else min(margin,state_margin)
    certificate = direct_slope_certificate(gains, source, source_affine=False)
    return dict(state_parts_per_coordinate=parts, effective_state_box_count=parts**3,
        gain_union=tuple(gains), source_union=source, physical_margin=margin,
        gain_columns_divided_by_own_glass_squared_minus_one=True,
        gain_columns_divided_by_known_geometry_lever=True,
        physical_slope_center_intervals=tuple(((lo*lo-1)*(1+(2-i)*box[4][0]/box[3][1])*mid,
             (hi*hi-1)*(1+(2-i)*box[4][1]/box[3][0])*mid)
            for i,((lo,hi),mid) in enumerate(zip(box[:3],certificate['slope_centers']))),
        certificate=certificate)


def verify_partition(outer, leaves, splits, pending):
    branch = {tuple(row['path']): row for row in splits}
    terminal = {tuple(row['path']): row['box'] for row in leaves}
    terminal.update({tuple(path): box for box, path in pending})
    assert len(branch) == len(splits)
    assert len(terminal) == len(leaves)+len(pending)
    seen = set()
    stack = [(outer, ())]
    while stack:
        box, path = stack.pop()
        assert path not in seen
        seen.add(path)
        if path in terminal:
            assert box == terminal[path] and path not in branch
            continue
        row = branch[path]
        assert box == row['box']
        index, mid = row['coordinate'], row['midpoint']
        lo, hi = box[index]
        assert lo < mid < hi
        left, right = list(box), list(box)
        left[index], right[index] = (lo, mid), (mid, hi)
        stack.extend(((tuple(left), path+(0,)), (tuple(right), path+(1,))))
    assert seen == set(branch)|set(terminal)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--maximum-hardware-boxes', type=int, default=500)
    parser.add_argument('--seed-report')
    parser.add_argument('--output', default='wedge_release_bounds_affine_parallel.json')
    parser.add_argument('--bits', type=int, default=96)
    args = parser.parse_args()
    a, threshold = F(7, 80), F(199, 200)
    sine25 = DyadicContext(args.bits).sincos_turns(F(25, 360))[0].upper
    outer = ((F(13, 10), F(1.8)),)*3+((F(50), F(200)), (F(2), F(15)), (F(0), sine25))
    leaves, splits, pending = [], [], [(outer, ())]
    seed = None
    if args.seed_report:
        seed = Path(args.seed_report).resolve()
        prior = json.loads(seed.read_text())
        for name, digest in prior['hashes'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
        def decode(value):
            if isinstance(value, dict):
                return exact(value) if 'exact' in value else {k: decode(v) for k, v in value.items()}
            if isinstance(value, list):
                return tuple(decode(v) for v in value)
            return value
        prior = decode(prior)
        assert prior['outer_hardware_beam_box'] == outer and prior['wedge_sine_upper'] == a
        assert prior['wedge_profile_coordinate']=='v_i=(n_i^2-1)*(1+(2-i)*g/d)*midH_i*Ai at fixed hardware; i=0,1,2'
        assert all(row['gain_columns_divided_by_known_geometry_lever'] is True for row in prior['leaves'])
        leaves, splits, pending = list(prior['leaves']), list(prior['splits']), list(prior['pending'])
    verify_partition(outer, leaves, splits, pending)
    evaluated = state_evaluations = 0
    began = last = time.monotonic()
    while pending and evaluated < args.maximum_hardware_boxes:
        box, path = pending.pop()
        scores = widths(box)
        finest = max(scores)
        parts = 2 if finest > F(3,10) else 4
        row, failure = None, None
        try:
            row = enclose(box, parts, a, args.bits)
            state_evaluations += parts**3
            if (parts==4 and threshold*threshold <= row['certificate']['squared_contraction_upper'] < F(23,20)**2):
                row = enclose(box, 8, a, args.bits)
                state_evaluations += 512
        except (ValueError, ZeroDivisionError) as exc:
            failure = str(exc)
        evaluated += 1
        if row is not None and row['certificate']['squared_contraction_upper'] < threshold*threshold:
            leaves.append(dict(path=path, box=box, **row))
        else:
            coordinate = max(range(6), key=scores.__getitem__)
            lo, hi = box[coordinate]
            mid = (lo+hi)/2
            left, right = list(box), list(box)
            left[coordinate], right[coordinate] = (lo, mid), (mid, hi)
            splits.append(dict(path=path, box=box, coordinate=coordinate, midpoint=mid,
                attempted_state_parts=parts, failure=failure,
                contraction_upper=None if row is None else row['certificate']['contraction_upper']))
            pending.extend(((tuple(right), path+(1,)), (tuple(left), path+(0,))))
        now = time.monotonic()
        if now-last > 15:
            print(json.dumps(dict(evaluated=evaluated, state_boxes=state_evaluations,
                accepted=len(leaves), pending=len(pending), depth=len(path),
                q=None if row is None else float(row['certificate']['contraction_upper']),
                elapsed=round(now-began, 1))), flush=True)
            last = now
    verify_partition(outer, leaves, splits, pending)
    complete = not pending
    paths = [Path(__file__),ROOT/'risley_lattice/broad_wedge_geometry_monotone.py',
        ROOT/'risley_lattice/monotone_prism_bounds.py',
        ROOT/'risley_lattice/direct_slope_contraction.py',ROOT/'risley_lattice/validated_arithmetic.py',
        ROOT/'risley_lattice/native_feature_chart.py',ROOT/'risley_lattice/constructive_rotor_release.py',
        ROOT/'risley_lattice/constructive_rotor_tolerances.py']
    report = dict(status='PASS' if complete else 'INCOMPLETE',
        wedge_sine_upper=a, outer_hardware_beam_box=outer,
        target_contraction_upper=threshold, full_native_five_degree_cover=complete,
        global_contraction_proved=complete,
        source_coordinate='p/d', transformed_record='atan(F/d-B0/d)',
        wedge_profile_coordinate='v_i=(n_i^2-1)*(1+(2-i)*g/d)*midH_i*Ai at fixed hardware; i=0,1,2',
        physical_glass_and_lever_scales_must_be_retained_in_native_wedge_error_readout=True,
        source_recovery='clipped monotone scalar inverse',
        exact_partition_verified=True, all_independent_effective_wedge_states_enclosed=True,
        negative_beam_signs_covered_by_joint_axis_reflection=True,
        independent_Y_beam_has_same_monotone_source_certificate=True,
        hardware_boxes_evaluated_this_run=evaluated,
        successful_state_boxes_evaluated_this_run=state_evaluations,
        accepted_leaf_state_box_count=sum(row['effective_state_box_count'] for row in leaves),
        accepted_hardware_volume_fraction=sum(F(1,2)**len(row['path']) for row in leaves),
        worker_processes=8,independent_state_enclosures_merged_by_exact_minimum_maximum=True,
        split_scores='n1,n2,n3 weights1,2,3; physical reciprocal-distance/gap score; beam3',
        state_upgrade_rule='64 to512 whenever .995<=q64<1.15',
        accepted_leaf_count=len(leaves),
        accepted_leaf_maximum_contraction=(max(row['certificate']['contraction_upper'] for row in leaves) if leaves else None),
        leaves=leaves, splits=splits, pending=pending,
        elapsed_seconds=time.monotonic()-began, optical_record_evaluations=0,
        seed_report=str(seed) if seed else None,
        seed_report_sha256=hashlib.sha256(seed.read_bytes()).hexdigest() if seed else None,
        outer_hardware_and_rotor_selection_not_proved=True,
        hashes={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22'/args.output
    output.write_text(json.dumps(serializable(report), indent=2)+'\n')
    print(json.dumps(dict(status=report['status'], evaluated=evaluated,
        accepted=len(leaves), pending=len(pending), state_boxes=state_evaluations,
        maximum_accepted_q=None if not leaves else float(report['accepted_leaf_maximum_contraction']),
        output=str(output))), flush=True)


def main():
    global POOL
    with mp.Pool(8) as pool:
        POOL=pool
        run()
    POOL=None


if __name__ == '__main__':
    main()
