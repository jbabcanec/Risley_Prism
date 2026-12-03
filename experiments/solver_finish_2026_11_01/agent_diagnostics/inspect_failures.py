"""Read-only diagnostics; truth is used only to synthesize and score records."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice import battery_cases, vec2pat
from risley_lattice.spectral import extract_speeds
from risley_lattice.angles import angle_init, nominal_rest, proj_phases

def serial(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    raise TypeError(type(v).__name__)

if __name__ == '__main__':
    rows=[]
    for i in (3,9,17):
        truth = battery_cases()[i]
        pat = vec2pat(truth)
        for frontend in ('pencil','fft'):
            start=time.perf_counter()
            N,info=extract_speeds(pat,0.05,frontend=frontend)
            row=dict(i=i,frontend=frontend,elapsed=time.perf_counter()-start,
                     truth=truth,N=N,info=info)
            if N is not None:
                phase,amp = (info['phases'],info['amps']) if 'phases' in info else proj_phases(pat,N)
                row['init_angles']=angle_init(N,phase,amp,nominal_rest(pat))
            rows.append(row)
            print(json.dumps(row,default=serial),flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(rows,default=serial,indent=2))
