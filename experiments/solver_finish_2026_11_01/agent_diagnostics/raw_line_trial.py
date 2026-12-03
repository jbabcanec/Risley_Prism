"""Try observation-derived raw-line initializations, independent of truth values."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from risley_lattice import battery_cases,vec2pat
from risley_lattice.angles import angle_init,nominal_rest,proj_phases
from risley_lattice.solve import trf
from risley_lattice.model import LO,HI

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--i',type=int,required=True)
    ap.add_argument('--frontend',choices=['pencil','fft'],required=True)
    ap.add_argument('--phase',choices=['raw','project'],default='raw')
    ap.add_argument('--nfev',type=int,default=400)
    a=ap.parse_args()
    rows=json.loads(Path(__file__).with_name('inspect_failures.json').read_text())
    row=next(r for r in rows if r['i']==a.i and r['frontend']==a.frontend)
    info=row['info']
    ids=np.argsort(-np.array(info['line_amplitudes']))[:3]
    ids=ids[np.argsort(-np.abs(np.array(info['lines'])[ids]))]
    N=np.array(info['lines'])[ids]
    phase=np.array(info['line_phases'])[ids]
    amps=np.array(info['line_amplitudes'])[ids]
    truth=battery_cases()[a.i]
    pat=vec2pat(truth)
    if a.phase=='project': phase,amps=proj_phases(pat,N)
    rest=nominal_rest(pat)
    ax,ay,amb=angle_init(N,phase,amps,rest)
    x0=np.r_[N,ax,ay,rest]
    start=time.perf_counter()
    x,mse=trf(x0,pat.reshape(-1),np.repeat(info['mask'],2),LO,HI,max_nfev=a.nfev)
    result=dict(i=a.i,frontend=a.frontend,phase=a.phase,nfev=a.nfev,
        elapsed=time.perf_counter()-start,N=N.tolist(),x0=x0.tolist(),x=x.tolist(),
        mse=mse,err=float(np.max(np.abs(x-truth))))
    name=f'raw_line_i{a.i}_{a.frontend}_{a.phase}_{a.nfev}.json'
    Path(__file__).with_name(name).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
