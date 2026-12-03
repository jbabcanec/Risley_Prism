"""Fast deterministic noise-only LP and a short blend path, proposals only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent.parent/'continuation_2026_10_12'/'curvature_certificate'
sys.path.insert(0,str(OLD))
from proposal import lp_projection
from taylor_certificate import evaluate,jsonable

def run():
    start=time.perf_counter()
    z=np.load(OLD/'proposal_lp_third.npz')
    old=np.load(OLD/'projection_fixed_box.npz')['C']
    proposal=lp_projection(z['J'],np.zeros_like(z['H']),1e-6,0)
    np.savez_compressed(HERE/'projection_noise_only.npz',C=proposal)
    records=[]
    for mix in [1,.5,.25]:
        C=mix*proposal+(1-mix)*old
        tag=str(mix).replace('.','p')
        dest=HERE/f'projection_noise_blend_{tag}.npz'
        np.savez_compressed(dest,C=C)
        result=evaluate(C,3)
        response=np.linalg.solve(np.eye(18)-result['derivative_majorant'],result['L'])
        result['noise_response_float_proposal']=response
        result['clamped_eta_float_proposal']=float(1/max(response)) if min(response)>0 else None
        result['blend_fraction']=mix
        result['elapsed_seconds']=time.perf_counter()-start
        result['scope']='Outward K and L recomputation on unchanged box; clamped_eta_float_proposal needs separate rational certification.'
        result['projection_path']=str(dest)
        result['projection_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
        result['verifier_source_sha256']=hashlib.sha256((OLD/'taylor_certificate.py').read_bytes()).hexdigest()
        result['design_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (HERE/f'projection_noise_blend_{tag}.json').write_text(json.dumps(jsonable(result),indent=2)+'\n')
        row={k:result[k] for k in ('blend_fraction','q_upper','selfmap_max','clamped_eta_float_proposal','elapsed_seconds')}
        records.append(row);print(row,flush=True)
    (HERE/'projection_noise_blends_summary.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':run()
