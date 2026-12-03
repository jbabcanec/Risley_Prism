"""Targeted numerical diagnosis of the 15 unresolved first-1024 regions.

At every optical point the output and first-face derivative are affine in
source, gap and screen distance. Their three-variable LP is solved by all
box corners and all box-edge intersections with the two output planes.
This is a numerical diagnostic, never an upper-bound or exclusion proof.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
from itertools import product
import hashlib,json,time
import numpy as np
from scipy.optimize import differential_evolution

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
LO=np.array([-5.,2.,50.]);HI=np.array([5.,15.,200.]);S=np.sin(np.pi/10)


def rays(x,u,n):
    B=np.sqrt(n*n-x*x);v=np.sqrt(1-u*u);vin=np.sqrt(1-x*x)
    L=np.sqrt((B-v)**2+(u-x)**2);c=(B-v)/L;s=(u-x)/L
    q=(B*u-x*v)/L;E=(B*v+x*u-1)/L;D=(n*n-B*v-x*u)/L
    A=B*E/(v*D);C=B*(s*D+q*E*v)/(D*D)
    J=-s*(n*n-1)*(q*q*v/D**3+c/(D*(D+E)))
    K=A*A*v**3/vin**3;R=3*n*n*E*E*v/(B*D*D)
    return dict(B=B,v=v,L=L,c=c,s=s,q=q,E=E,D=D,A=A,C=C,J=J,K=K,R=R,T=u/v,g=x/B)


def coefficients(points):
    points=np.atleast_2d(points);x,u1,u2,u3,n1,n2,n3=points.T
    a=rays(x,u1,n1);b=rays(u1,u2,n2);c=rays(u2,u3,n3)
    K32=c['K']*b['K'];J32=c['K']*b['J']+c['J']*b['A']
    M=a['A']*J32-K32*a['C'];L=K32+J32*a['T']+c['K']+c['J']*b['T']
    constant=3*J32*b['g']+c['K']*b['R']+3*c['J']*c['g']+c['R']
    offset=6*x/np.sqrt(1-x*x)+3*a['g']
    factor=a['v']*(a['D']-a['E'])/(a['c']*a['E']*b['A']*c['A']*c['v']**3)
    wc=factor[:,None]*np.column_stack((M,L,np.ones(len(x))));w0=factor*(M*offset+constant)
    aa=a['A']*b['A']*c['A'];bb=c['A']*(b['A']*a['T']+b['T']);cc=c['T']
    yc=np.column_stack((aa,bb,cc));y0=aa*offset+3*c['A']*b['A']*b['g']+3*c['A']*c['g']
    violation=np.zeros(len(x))
    for r,floor in zip((a,b,c),(.3,1/6,.4)):
        violation+=np.maximum(np.abs(r['s'])-S,0)+np.maximum(floor-r['E'],0)+np.maximum(-r['c'],0)+np.maximum(-r['D'],0)
    return wc,w0,yc,y0,violation,(a,b,c)


def geometry_lp(wc,w0,yc,y0,radius):
    count=len(w0);best=np.full(count,-np.inf);hardware=np.full((count,3),np.nan)
    def consider(z,extra=None):
        nonlocal best,hardware
        if z.ndim==1:z=np.tile(z,(count,1))
        y=y0+np.einsum('ij,ij->i',yc,z);w=w0+np.einsum('ij,ij->i',wc,z)
        valid=np.all((z>=LO-1e-10)&(z<=HI+1e-10),axis=1)&(np.abs(y)<=radius+1e-9)&np.isfinite(w)
        if extra is not None:valid&=extra
        improve=valid&(w>best);best[improve]=w[improve];hardware[improve]=z[improve]
    for choice in product((0,1),repeat=3):consider(np.where(choice,HI,LO))
    for free in range(3):
        other=[j for j in range(3) if j!=free]
        for choice in product((0,1),repeat=2):
            z=np.tile(LO,(count,1));z[:,other]=[HI[j] if bit else LO[j] for j,bit in zip(other,choice)]
            for side in (-1,1):
                rhs=side*radius-y0-sum(yc[:,j]*z[:,j] for j in other)
                z[:,free]=rhs/yc[:,free]
                consider(z,np.abs(yc[:,free])>1e-14)
    return best,hardware


def value(points,radius,details=False):
    with np.errstate(all='ignore'):
        wc,w0,yc,y0,violation,stages=coefficients(points)
        best,hardware=geometry_lp(wc,w0,yc,y0,radius)
        ymin=y0+np.sum(np.where(yc>=0,yc*LO,yc*HI),axis=1)
        ymax=y0+np.sum(np.where(yc>=0,yc*HI,yc*LO),axis=1)
        violation+=np.maximum(ymin-radius,0)/100+np.maximum(-radius-ymax,0)/100
        valid=(violation<=2e-14)&np.isfinite(best)
        objective=np.where(valid,-best,1e5+1e5*violation)
        objective=np.nan_to_num(objective,nan=1e9,posinf=1e9,neginf=1e9)
    if details:return objective,best,hardware,stages,yc,y0,violation
    return objective


def forward(x,faces,indices,hardware):
    source,gap,distance=hardware;P=source+6*x/np.sqrt(1-x*x)
    for j,(s,n) in enumerate(zip(faces,indices)):
        B=np.sqrt(n*n-x*x);c=np.sqrt(1-s*s);q=c*x+s*B;D=c*B-s*x;E=np.sqrt(1-q*q)
        u=c*q-s*E;v=s*q+c*E;A=B*E/(v*D)
        P=A*(P+3*x/B)+(distance if j==2 else gap)*u/v;x=u
    return P


if __name__=='__main__':
    started=time.perf_counter();pending_path=HERE.parent/'ibex/first_face_upper/weighted_60s.json'
    pending=json.loads(pending_path.read_text())['result']['frontier']
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    radius=max(abs(row[0]) for row in record['positions'])+record['eta'];rng=np.random.default_rng(20261101);results=[]
    for index,row in enumerate(pending):
        bounds=np.array(row['box']);lo,hi=bounds.T
        sample=lo+(hi-lo)*rng.random((2048,7));sample=np.vstack((sample,(lo+hi)/2,np.array(list(product(*bounds)))))
        objective=value(sample,radius);sample_feasible_count=int(np.count_nonzero(objective<0));order=np.argsort(objective);initial=sample[order[:112]]
        result=differential_evolution(lambda z:value(z.T,radius),row['box'],seed=20261101+index,init=initial,
            maxiter=100,polish=False,tol=1e-9,atol=0,vectorized=True,updating='deferred')
        z=result.x;objective,best,hardware,stages,yc,y0,violation=value(z[None,:],radius,True)
        valid=bool(objective[0]<0)
        saved=dict(pending_index=index,path=row['path'],box=row['box'],feasible_sample_count=sample_feasible_count,
            numerical_physical_feasible=valid,air_point=z.tolist(),numerical_derivative=float(best[0]) if valid else None,
            numerical_violation=float(violation[0]),function_population_calls=result.nfev)
        if valid:
            faces=np.array([r['s'][0] for r in stages]);hw=hardware[0]
            h=1e-7;up=faces.copy();down=faces.copy();up[0]+=h;down[0]-=h
            derivative=(forward(z[0],up,z[4:],hw)-forward(z[0],down,z[4:],hw))/(2*h)
            saved.update(geometry_source_gap_screen=hw.tolist(),projected_faces=faces.tolist(),
                output=float(y0[0]+yc[0]@hw),finite_difference_derivative=float(derivative),
                relative_derivative_discrepancy=float(abs(derivative-best[0])/max(1,abs(best[0]))),
                root_values=[float(r['E'][0]) for r in stages],gain_values=[float(r['A'][0]) for r in stages])
        results.append(saved);print(json.dumps({k:saved[k] for k in ('pending_index','numerical_physical_feasible','numerical_derivative','numerical_violation')}),flush=True)
    best=max((r for r in results if r['numerical_physical_feasible']),key=lambda r:r['numerical_derivative'],default=None)
    report=dict(schema='pending_first_upper_point_lp_diagnostic.v1',status='NUMERICAL_DIAGNOSTIC_ONLY',
        pending_source_sha256=hashlib.sha256(pending_path.read_bytes()).hexdigest(),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),output_strip_abs_upper=radius,
        point_coordinate_order=['beam_sine','u1','u2','u3','n1','n2','n3'],
        geometry_lp='All8boxcorners and24edge/output-plane intersections, originalsource/gap/screenbounds',
        results=results,largest_found=best,seconds=time.perf_counter()-started,
        rigorous_partial_upper_proved=False,rigorous_counterexample_proved=False,candidate_or_truth_read=False,global_recovery_proved=False)
    out=HERE/'first_upper_pending_lp_probe_v2.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(maximum_found=None if best is None else best['numerical_derivative'],seconds=report['seconds'])),flush=True)
