"""Frozen raw-line rescue, held-out records; all choices use observations only.

Rule: pencil then FFT; largest-amplitude 3 finite nonzero in-prior lines,
sort by abs speed; use associated raw phases/amplitudes; nominal rest;
ordinary exact-numpy TRF 400; stop at masked MSE < 1e-12.
Truth only creates/scorers records; physical point check uses every sample.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from risley_lattice import battery_cases,vec2pat
from risley_lattice.angles import angle_init,nominal_rest
from risley_lattice.solve import trf
from risley_lattice.spectral import extract_speeds
from risley_lattice.model import LO,HI
from risley_lattice.fmodel import forward_point
from risley_lattice.ivx import MarginError

def physical(x,y):
    try:
        mid,rad,margins=forward_point(x,n_points=len(y),time_limit=len(y)*.05)
        return dict(status='all_sample_margins_positive',margins=margins,
                    max_record_discrepancy_upper=float(np.max(abs(mid-y.ravel())+rad)))
    except MarginError as exc:
        return dict(status='margin_failure',message=str(exc),proved_violation=bool(getattr(exc,'proved_violation',False)),
                    certified_upper=getattr(exc,'certified_upper',None),sample_index=getattr(exc,'sample_index',None))

def recover(y):
    rest=nominal_rest(y);best=(None,np.inf,None);trials=[]
    for frontend in ('pencil','fft'):
        start=time.perf_counter();_,info=extract_speeds(y,.05,frontend=frontend)
        lines=np.asarray(info.get('lines',[]),float);amps=np.asarray(info.get('line_amplitudes',[]),float)
        phases=np.asarray(info.get('line_phases',[]),float)
        if not (lines.ndim==amps.ndim==phases.ndim==1 and len(lines)==len(amps)==len(phases)):
            trials.append(dict(frontend=frontend,status='malformed_lines'));continue
        ids=np.flatnonzero(np.isfinite(lines)&np.isfinite(amps)&np.isfinite(phases)&(abs(lines)<=3.5)&(abs(lines)>0)&(amps>0))
        ids=ids[np.argsort(-amps[ids],kind='stable')][:3]
        if len(ids)<3:
            trials.append(dict(frontend=frontend,status='fewer_than_three_lines'));continue
        ids=ids[np.argsort(-abs(lines[ids]),kind='stable')]
        N=lines[ids];ax,ay,_=angle_init(N,phases[ids],amps[ids],rest)
        x0=np.r_[N,ax,ay,rest]
        mask=np.repeat(info.get('mask',np.ones(len(y),bool)),2)
        x,mse=trf(x0,y.ravel(),mask,LO,HI,max_nfev=400)
        trials.append(dict(frontend=frontend,N=N.tolist(),mse=mse,elapsed=time.perf_counter()-start,
                           masked_samples=int(len(y)-np.count_nonzero(mask)//2)))
        if mse<best[1]:best=(x,mse,frontend)
        if mse<1e-12:break
    return best,trials

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=20261101)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=12)
    ap.add_argument('--audit-saved',action='store_true');a=ap.parse_args()
    if a.audit_saved:
        rows=[]
        for i,frontend in ((3,'fft'),(17,'pencil')):
            row=json.loads(Path(__file__).with_name(f'raw_line_i{i}_{frontend}_raw_400.json').read_text())
            row['physical_all_samples']=physical(row['x'],vec2pat(battery_cases()[i]));rows.append(row)
        Path(__file__).with_name('recovered_physical_audit.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps(rows),flush=True)
    else:
        cases=battery_cases(n=a.stop,seed=a.seed)
        dest=Path(__file__).with_name(f'raw_frozen_seed{a.seed}_{a.start}_{a.stop}.jsonl')
        with dest.open('w') as out:
            for i in range(a.start,a.stop):
                y=vec2pat(cases[i]);start=time.perf_counter();(x,mse,route),trials=recover(y)
                row=dict(seed=a.seed,i=i,mse=mse,route=route,elapsed=time.perf_counter()-start,trials=trials,
                    err=float(np.max(abs(x-cases[i]))) if x is not None else None,
                    x=x.tolist() if x is not None else None,
                    physical_all_samples=physical(x,y) if x is not None else None)
                out.write(json.dumps(row)+'\n');out.flush();print(json.dumps(row),flush=True)
