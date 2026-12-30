"""Candidate-independent numerical target diagnostic, never an exclusion proof.

For each native scalar ray, solve the three-dimensional affine geometry
minimum by enumerating box vertices and intersections with the output strip.
Only the final selected point is checked by independent exact interval AD.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
from fractions import Fraction as F
import itertools,json,time,hashlib
import numpy as np
from scipy.optimize import differential_evolution
from native_direction_caps import ROOT,HERE,plain
from check_later_partial_lower_v1 import differentiated_forward
from risley_lattice.validated_arithmetic import DyadicContext


def coefficients(z,perturb=False):
    x=z[0];stages=[];source_coeff=1.;gap_coeff=0.;constant=6*x/np.sqrt(1-x*x)
    for j in range(3):
        s=complex(z[1+j],1e-20 if j==1 and perturb else 0);n=z[4+j]
        c=np.sqrt(1-s*s);B=np.sqrt(n*n-x*x);q=c*x+s*B
        if abs(q.real)>=1:raise ValueError('TIR')
        E=np.sqrt(1-q*q);u=c*q-s*E;v=s*q+c*E;D=c*B-s*x
        if min(E.real,v.real,D.real)<=0:raise ValueError('Wrong physical branch')
        A=B*E/(v*D);T=u/v
        source_coeff=A*source_coeff;gap_coeff=A*gap_coeff+(T if j<2 else 0)
        constant=A*(constant+3*x/B);x=u;stages.append((u,E,v))
    return np.array([source_coeff,gap_coeff,T,constant]),stages


def geometry_min(z,R):
    try:
        values,_=coefficients(z,True)
    except ValueError:return 1e8,None
    y=values.real;w=values.imag/1e-20;bounds=((-5.,5.),(2.,15.),(50.,200.));points=[]
    for corner in itertools.product(*bounds):
        p=np.array(corner);output=y[:3]@p+y[3]
        if -R<=output<=R:points.append(p)
    for free in range(3):
        if abs(y[free])<1e-14:continue
        fixed=[j for j in range(3) if j!=free]
        for ends in itertools.product(*(bounds[j] for j in fixed)):
            for target in (-R,R):
                p=np.zeros(3);p[fixed]=ends;p[free]=(target-y[3]-y[fixed]@p[fixed])/y[free]
                if bounds[free][0]<=p[free]<=bounds[free][1]:points.append(p)
    if not points:return 1e8,None
    p=max(points,key=lambda a:w[:3]@a+w[3]);return -float(w[:3]@p+w[3]),p


def main():
    start=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    R=max(abs(F(row[0]))+F(record['eta']) for row in record['positions'])
    # Interior strip gives the selected floating point room for exact replay.
    radius=float(R)-1e-7;s=np.sin(np.deg2rad(18));x=np.sin(np.deg2rad(25))
    bounds=[(-x,x)]+[(-s,s)]*3+[(1.3,1.8)]*3
    fit=differential_evolution(lambda z:geometry_min(z,radius)[0],bounds,seed=20261101,popsize=10,maxiter=70,tol=1e-7,polish=False,workers=1)
    val,geom=geometry_min(fit.x,radius);I=DyadicContext(192).interval
    ray=differentiated_forward(I(F(float(fit.x[0]))),[I(F(float(v))) for v in fit.x[1:4]],
        [I(F(float(v))) for v in fit.x[4:]],tuple(F(float(v)) for v in geom),1)
    assert -R<ray.x.lower<=ray.x.upper<R
    report=dict(status='EXACTLY_CHECKED_NATIVE_POINT_ONLY',all_original_scalar_priors_retained=True,candidate_or_truth_read=False,
        native_scalar_point=fit.x.tolist(),geometry=geom.tolist(),numerical_partial=-val,
        exact_derivative_interval=(ray.d.lower,ray.d.upper),exact_output_interval=(ray.x.lower,ray.x.upper),output_radius=R,
        numerical_global_optimality_claimed=False,any_uniform_lower_claimed=False,global_recovery_proved=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        evaluations=fit.nfev,seconds=time.perf_counter()-start)
    out=HERE/'second_partial_native_maximum_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(report),indent=2)+'\n')
    print(json.dumps(dict(partial_interval=[float(ray.d.lower),float(ray.d.upper)],output_interval=[float(ray.x.lower),float(ray.x.upper)],evaluations=fit.nfev,seconds=report['seconds'])),flush=True)


if __name__=='__main__':main()
