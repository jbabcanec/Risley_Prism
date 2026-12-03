"""Analytic witness, strict accuracy comparison, grid and input checks."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.model import LO,HI
from risley_lattice.ambiguity import certify_pair


def main():
    a=(LO+HI)/2
    # Flat plates with a normal beam: F=(beam_px,beam_py), for every time.
    a[:9]=0.;a[14:]=0.
    b=a.copy();b[16]=.02
    y=np.zeros((40,2));y[:,0]=.01
    tol=np.full(18,.009)
    result=certify_pair(a,b,n_points=40,time_limit=2.,pattern=y,eta=.01001,tolerance=tol)
    assert result['ok'] and result['uniform_accuracy_impossible'] and result['actual_accuracy_impossible']
    assert .02<=result['separation_upper']<.02000001
    assert .00999999<result['coordinate_floors'][16]<=.01
    assert result['exceeds_tolerance'].sum()==1
    small=certify_pair(a,b,n_points=40,time_limit=2.,pattern=y,eta=.00999,tolerance=tol)
    assert not small['uniform_accuracy_impossible'] and not small['actual_accuracy_impossible']
    exact_tol=certify_pair(a,b,n_points=40,time_limit=2.,eta=.01001,tolerance=np.full(18,.01))
    assert not exact_tol['uniform_accuracy_impossible']  # strictly greater is required
    for kwargs in [dict(eta=-1),dict(eta=np.nan),dict(n_points=40,pattern=y[:20]),
                   dict(smask=np.zeros(200,bool)),dict(time_limit=0),dict(tolerance=np.ones(3))]:
        try:certify_pair(a,b,**kwargs)
        except ValueError:pass
        else:raise AssertionError(kwargs)
    identity=certify_pair(a,a,n_points=40,time_limit=2.,eta=1e-5,tolerance=tol)
    assert np.all(identity['coordinate_floors']==0) and not identity['uniform_accuracy_impossible']
    print('PASS: analytic pair, actual/common observations, strict tolerance, identity, grids, invalid inputs')

if __name__=='__main__':main()
