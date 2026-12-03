import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
from risley_lattice import battery_cases,vec2pat
from risley_lattice.frequency_candidates import solve18_frequency_candidates
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--i',required=True,type=int);a=ap.parse_args()
    truth=battery_cases()[a.i];pat=vec2pat(truth)
    start=time.perf_counter()
    x,mse,how,info=solve18_frequency_candidates(pat,max_lines=3,keep=2,screen_nfev=16,refine_nfev=120)
    result=dict(i=a.i,elapsed=time.perf_counter()-start,mse=mse,how=how,
                x=x.tolist() if x is not None else None,err=float(np.max(abs(x-truth))) if x is not None else None,
                trials=info['trials'],screen=info['screen'])
    Path(__file__).with_name(f'existing_candidates_i{a.i}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
