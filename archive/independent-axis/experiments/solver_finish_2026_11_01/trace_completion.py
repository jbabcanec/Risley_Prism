import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'.codex-deps')]
import numpy as np
import risley_lattice.solve as S
import risley_lattice.separable as P
from risley_lattice import battery_cases,vec2pat
original=S.trf
def trf(*args,**kwargs):
    start=time.perf_counter()
    print('canonical start',kwargs.get('max_nfev'),flush=True)
    result=original(*args,**kwargs)
    print('canonical end',time.perf_counter()-start,result[1],flush=True)
    return result
S.trf=trf
projected=P.trf_separable
def reduced(*args,**kwargs):
    start=time.perf_counter()
    print('projected start',kwargs.get('max_nfev'),flush=True)
    result=projected(*args,**kwargs)
    print('projected end',time.perf_counter()-start,result[1],flush=True)
    return result
P.trf_separable=reduced
truth=battery_cases()[9]
pattern=vec2pat(truth)
print('extract start',flush=True)
start=time.perf_counter()
info=S._prep(pattern)
print('extract end',time.perf_counter()-start,info[1],flush=True)
result=S.solve18(pattern,completion='separable',raw_lines=False)
print('finished',result[1:3],np.max(abs(result[0]-truth)),flush=True)
