"""Bounded comparison of full-box gain enclosures; no optical records."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.broad_wedge_inverse import direct_wedge_gain_box
from risley_lattice.broad_wedge_monotone_inverse import monotone_wedge_gain_box
from risley_lattice.broad_wedge_geometry import geometry_wedge_gain_box
from risley_lattice.direct_slope_contraction import direct_slope_certificate
from risley_lattice.constructive_error_budget import serializable

def decode(value):
    if isinstance(value,dict):
        return F(value['exact']) if 'exact' in value else {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):
        return tuple(decode(v) for v in value)
    return value

def enclose(kernel,box,parts,a=F(7,80),bits=96):
    gains=[(None,None)]*3
    source=(None,None)
    margin=None
    for indices in product(range(parts),repeat=3):
        states=tuple((-a+2*a*i/parts,-a+2*a*(i+1)/parts) for i in indices)
        kwargs=dict(bits=bits,effective_wedge_intervals=states)
        if kernel is not geometry_wedge_gain_box:
            kwargs.update(distance_normalized=True,glass_gain_normalized=True)
        result=kernel(box[:3],box[3],box[4],box[5],a,**kwargs)
        for j,(lo,hi) in enumerate(result['angle_flattened_wedge_gain_intervals']):
            old=gains[j]
            gains[j]=(lo if old[0] is None else min(old[0],lo),hi if old[1] is None else max(old[1],hi))
        lo,hi=result['angle_flattened_source_gain_interval']
        source=(lo if source[0] is None else min(source[0],lo),hi if source[1] is None else max(source[1],hi))
        margin=result['minimum_physical_margin'] if margin is None else min(margin,result['minimum_physical_margin'])
    return dict(gains=gains,source=source,margin=margin,certificate=direct_slope_certificate(gains,source,source_affine=False))

def main():
    seed=ROOT/'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_glass_cover3.json'
    prior=decode(json.loads(seed.read_text()))
    boxes=[('root',prior['outer_hardware_beam_box'])]+[(f'pending_{i}_depth_{len(prior["pending"][i][1])}',prior['pending'][i][0]) for i in (0,2,4,5,9)]
    rows=[]
    for label,box in boxes:
        for kernel in (monotone_wedge_gain_box,geometry_wedge_gain_box):
            for parts in (2,4):
                began=time.monotonic()
                row=dict(box_label=label,box=box,kernel=kernel.__name__,parts=parts)
                try:
                    row.update(status='ENCLOSED',**enclose(kernel,box,parts))
                except (ValueError,ZeroDivisionError) as exc:
                    row.update(status='INCONCLUSIVE',reason=str(exc))
                row['seconds']=time.monotonic()-began
                rows.append(row)
                print(json.dumps(dict(label=label,kernel=kernel.__name__,parts=parts,status=row['status'],q=float(row['certificate']['contraction_upper']) if 'certificate' in row else None,reason=row.get('reason'),seconds=round(row['seconds'],3))),flush=True)
    files=[Path(__file__),ROOT/'risley_lattice/broad_wedge_inverse.py',ROOT/'risley_lattice/broad_wedge_monotone_inverse.py',ROOT/'risley_lattice/broad_wedge_geometry.py',ROOT/'risley_lattice/direct_slope_contraction.py']
    report=dict(status='DIAGNOSTIC_ONLY',complete_hardware_cover=False,optical_record_evaluations=0,rows=rows,seed_path=str(seed),seed_hash=hashlib.sha256(seed.read_bytes()).hexdigest(),hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    output=seed.parent/'wedge_release_bounds_kernel_compare.json'
    output.write_text(json.dumps(serializable(report),indent=2)+'\n')

if __name__=='__main__':
    main()
