"""Bounded refinement of a proved physical-box feature contraction cover."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from direct_feature_contraction_control import decode,verify_cover
from risley_lattice.direct_feature_contraction import geometry_feature_certificate
from risley_lattice.constructive_error_budget import serializable


def main():
    source=ROOT/'experiments/results/constructive_turbo_2026_09_22/direct_feature_a80_final.json'
    saved=json.loads(source.read_text())
    for name,digest in saved['hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    outer=tuple(tuple(map(decode,pair)) for pair in saved['original_geometry_box'])
    leaves=[];pending=[];target=F(4,5);limit=500
    for i,row in enumerate(saved['leaves']):
        if decode(row['certificate']['squared_contraction_upper'])<target*target:leaves.append(row)
        else:pending.append((tuple(tuple(map(decode,pair)) for pair in row['geometry_box']),(i,)))
    reused=len(leaves);evaluated=0;splits=[];started=time.monotonic();last=started
    while pending and evaluated<limit:
        box,path=pending.pop()
        row=geometry_feature_certificate(box,F(1,80),beam_parts=8,gram_lower=F(18,25))
        evaluated+=1
        if row['certificate']['squared_contraction_upper']<target*target:
            leaves.append(dict(path=path,**row))
        else:
            scores=[(hi-lo)/(lo-1) for lo,hi in box[:3]]
            scores+=[(box[3][1]-box[3][0])/box[3][0],
                     (box[4][1]-box[4][0])/(box[3][0]+box[4][0])]
            j=max(range(5),key=scores.__getitem__);lo,hi=box[j];mid=(lo+hi)/2
            a=list(box);b=list(box);a[j]=(lo,mid);b[j]=(mid,hi)
            splits.append(dict(path=path,coordinate=j,midpoint=mid))
            pending.append((tuple(b),path+(1,)));pending.append((tuple(a),path+(0,)))
        now=time.monotonic()
        if now-last>20:
            print(json.dumps(dict(evaluated=evaluated,accepted=len(leaves),pending=len(pending),
                last_q=float(row['certificate']['contraction_upper']),seconds=round(now-started,1))),flush=True)
            last=now
    complete=not pending
    if complete:
        verify_cover([tuple(tuple(map(decode,pair)) for pair in row['geometry_box']) for row in leaves],outer)
    maximum=max(decode(row['certificate']['contraction_upper']) for row in leaves)
    report=dict(saved,status='PASS' if complete else 'INCOMPLETE',leaves=leaves,
        finite_partition_complete=complete,strict_target=target,maximum_contraction_upper=maximum,
        accepted_leaf_count=len(leaves),geometry_box_evaluations=evaluated,
        reused_certified_leaf_count=reused,maximum_new_box_evaluations=limit,
        split_tree=splits,unresolved_boxes=pending,
        full_cover_verified_by_exact_volume_and_pairwise_interior_disjointness=complete)
    paths=[Path(__file__),source,ROOT/'experiments/direct_feature_contraction_control.py',
        ROOT/'risley_lattice/direct_feature_contraction.py',ROOT/'risley_lattice/native_feature_chart.py',
        ROOT/'risley_lattice/physical_feature_bounds.py',ROOT/'risley_lattice/global_hardware_tail.py',
        ROOT/'risley_lattice/observable_hardware_route.py',ROOT/'risley_lattice/affine_validated_arithmetic.py',
        ROOT/'risley_lattice/validated_arithmetic.py']
    report['hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    out=ROOT/'experiments/results/constructive_turbo_2026_09_22/direct_feature_a80_q80.json'
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],output=str(out),new_evaluations=evaluated,
        reused_leaves=reused,leaves=len(leaves),maximum_q=float(maximum),
        elapsed_seconds=round(time.monotonic()-started,1),optical_record_evaluations=0)),flush=True)
    if not complete:raise SystemExit(2)


if __name__=='__main__':main()
