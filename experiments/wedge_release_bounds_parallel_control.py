"""Verify exact equality of serial and parallel interval aggregation."""
from fractions import Fraction as F
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from wedge_release_bounds_affine_cover_control import enclose as serial
import wedge_release_bounds_affine_parallel_control as parallel

def main():
    box=((F(3,2),F(3,2)),)*3+((F(50),F(200)),(F(2),F(15)),(F(0),F(1,10)))
    expected=serial(box,2,F(7,80),96)
    with mp.Pool(8) as pool:
        parallel.POOL=pool
        actual=parallel.enclose(box,2,F(7,80),96)
    parallel.POOL=None
    assert actual==expected
    files=[Path(__file__),Path(parallel.__file__),parallel.ROOT/'experiments/wedge_release_bounds_affine_cover_control.py',parallel.ROOT/'risley_lattice/broad_wedge_geometry_monotone.py',parallel.ROOT/'risley_lattice/monotone_prism_bounds.py']
    report=dict(status='PASS',exact_dictionary_equality=True,worker_processes=8,independent_effective_state_boxes=8,optical_record_evaluations=0,hashes={str(p.relative_to(parallel.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    out=parallel.ROOT/'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_parallel_control.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    main()
