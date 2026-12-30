"""Numerical counterexample search only; never an exclusion certificate."""
from pathlib import Path
import os,sys,json
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[3]
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np


def trace(s,n,x,p,g,d):
    v=np.sqrt(1-x*x);P=p+6*x/v;valid=np.ones(len(x),bool)
    for i in range(3):
        D=np.sqrt(n[:,i]**2-x*x);tg=x/D
        c=np.sqrt(1-s[:,i]**2);q=c*x+s[:,i]*D
        valid&=(1-q*q).real>0
        e=np.sqrt(1-q*q);u=c*q-s[:,i]*e;v=s[:,i]*q+c*e
        valid&=v.real>0
        T=u/v;m=s[:,i]/c;A=(1-m*T)/(1-m*tg)
        P=A*(P+3*tg)+(g if i<2 else d)*T;x=u
    return P,valid


def main():
    rng=np.random.default_rng(20261101);count=200000
    s=rng.uniform(-np.sin(np.deg2rad(18)),np.sin(np.deg2rad(18)),(count,3))
    n=rng.uniform(1.3,1.8,(count,3));x=np.sin(np.deg2rad(rng.uniform(-25,25,count)))
    p=rng.uniform(-5,5,count);g=rng.uniform(2,15,count);d=rng.uniform(50,200,count)
    value,valid=trace(s.astype(complex),n,x,p,g,d)
    derivatives=[]
    for i in range(3):
        perturbed=s.astype(complex);perturbed[:,i]+=1e-25j
        perturbed_value,_=trace(perturbed,n,x,p,g,d)
        derivatives.append(perturbed_value.imag/1e-25)
    jac=np.array(derivatives).T
    bad=valid&np.any(jac<0,axis=1)
    selected=np.flatnonzero(bad)[:5]
    report=dict(status='diagnostic_only',seed=20261101,trials=count,physical_count=int(valid.sum()),
        negative_derivative_count=int(bad.sum()),minimum_derivatives=jac[valid].min(axis=0).tolist(),
        witnesses=[dict(projected_faces=s[j].tolist(),indices=n[j].tolist(),beam_sine=float(x[j]),source=float(p[j]),
            gap=float(g[j]),workpiece_distance=float(d[j]),output=float(value[j].real),derivatives=jac[j].tolist()) for j in selected],
        global_monotonicity_proved=False,exclusion_claimed=False)
    path=Path(__file__).with_suffix('.json');path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
