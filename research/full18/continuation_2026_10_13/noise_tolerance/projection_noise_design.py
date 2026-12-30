"""Bounded deterministic projection redesign; LP outputs are proposals only.

Original box, observations and interval derivative caches remain unchanged.
The interval verifier recomputes K and L for every proposed frozen matrix.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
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


def run(eta,rows,tag):
    start=time.perf_counter()
    z=np.load(OLD/'proposal_lp_third.npz')
    u=np.load(OLD/'speed_fourth_proposal.npz')['U_fd']
    r=np.load(OLD/'radial3_optics_enclosures.npz')
    i,j=np.triu_indices(18)
    extra=(u[:,i,j,:]*np.where(i==j,1,2)[None,:,None]).reshape(400,-1)
    remainder=np.maximum(abs(r['c3_hess_lo']),abs(r['c3_hess_hi'])).sum((1,2))
    proposal=lp_projection(z['J'],z['H'],eta,.5,z['T_fd'],extra,
                          third_weight=1/6,extra_weight=1/12,rows=rows,
                          sample_penalty=remainder/20,
                          checkpoint=HERE/f'projection_noise_{tag}_rows.npz')
    C=np.load(OLD/'projection_fixed_box.npz')['C'].copy()
    C[rows]=proposal
    dest=HERE/f'projection_noise_{tag}.npz'
    np.savez_compressed(dest,C=C)
    result=evaluate(C,3)
    response=np.linalg.solve(np.eye(18)-result['derivative_majorant'],result['L'])
    result['noise_response_float_proposal']=response
    result['clamped_eta_float_proposal']=float(1/max(response))
    result['design_eta_float']=eta
    result['design_rows']=rows
    result['elapsed_seconds']=time.perf_counter()-start
    result['scope']='Outward K and L recomputation on unchanged box; clamped_eta_float_proposal needs separate rational certification.'
    result['projection_path']=str(dest)
    result['projection_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    result['verifier_source_sha256']=hashlib.sha256((OLD/'taylor_certificate.py').read_bytes()).hexdigest()
    result['design_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE/f'projection_noise_{tag}.json').write_text(json.dumps(jsonable(result),indent=2)+'\n')
    print({k:result[k] for k in ('q_upper','selfmap_max','clamped_eta_float_proposal','elapsed_seconds')},flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--eta',type=float,default=1e-6)
    ap.add_argument('--rows',type=int,nargs='+',default=[17,16,14,3])
    ap.add_argument('--tag',default='1e6_four')
    a=ap.parse_args();run(a.eta,a.rows,a.tag)
