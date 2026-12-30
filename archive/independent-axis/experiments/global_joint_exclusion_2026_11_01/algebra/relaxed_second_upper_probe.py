"""Diagnostic of the enlarged five-ray-plus-affine-source cap domain."""
from endpoint_secant_probe import *
from scipy.optimize import differential_evolution


def stage(x,u,n,eps):
    B=np.sqrt(n*n-x*x);vin=np.sqrt(1-x*x);v=np.sqrt(1-u*u);delta=np.sqrt((B-v)**2+(u-x)**2)
    c=(B-v)/delta;s=(u-x)/delta;q=(B*u-x*v)/delta;E=(B*v+x*u-1)/delta;D=E+delta
    with np.errstate(invalid='ignore',divide='ignore'):
        A=B*E/(v*D);K=B*B*E*E*v/(D*D*vin**3)
        J=-s*(n*n-1)*(q*q*v/D**3+c/(D*(D+E)));R=3*n*n*E*E*v/(B*D*D)
        C=B*(s*D+q*E*v)/(D*D)
    valid=(E>=eps)&(D>0)&(c>0)&(np.abs(s)<=np.sin(np.pi/10))
    return dict(B=B,vin=vin,v=v,s=s,c=c,q=q,E=E,D=D,A=A,K=K,J=J,R=R,C=C,g=x/B,T=u/v,valid=valid)


if __name__=='__main__':
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());radius=max(abs(r[0]) for r in record['positions'])+record['eta']
    def values(t):
        t=np.asarray(t);t=t[:,None] if t.ndim==1 else t
        x,y,z,n,N,Q,g,d=t;a=stage(x,y,n,1/6);b=stage(y,z,N,.4);T1=x/np.sqrt(1-x*x)
        with np.errstate(invalid='ignore',divide='ignore'):
            M=b['J']*a['A']-b['K']*a['C'];Lg=b['K']+M*T1+b['J']*a['T']
            H=d+M*(Q+3*a['g'])+g*Lg+3*b['J']*b['g']+b['R']
            K=a['v']*(n*n-1)*b['D']/(a['c']*a['E']*(a['D']+a['E'])*b['B']*b['E']*b['v']**2)
            Y=b['A']*(a['A']*(Q+g*T1+3*a['g'])+g*a['T']+3*b['g'])+d*b['T'];W=K*H
        valid=a['valid']&b['valid']&np.isfinite(W)&(np.abs(Y)<=radius)
        return W,Y,valid
    def objective(t):
        W,Y,valid=values(t);return np.where(valid,-W,1e9+np.nan_to_num(np.abs(Y),nan=1e6))
    start=time.perf_counter();bounds=[(0,.8),(-.96,.96),(-.9375,.9375),(1.3,1.8),(1.3,1.8),(-9.05,9.05),(2,15),(50,200)]
    result=differential_evolution(objective,bounds,popsize=16,maxiter=500,tol=1e-9,polish=False,seed=20261101,vectorized=True,updating='deferred',workers=1)
    W,Y,valid=values(result.x);report=dict(status='NUMERICAL_DIAGNOSTIC_ONLY',maximum_found=float(W[0]),output=float(Y[0]),qualified=bool(valid[0]),
        relaxed_ray_geometry_point=result.x.tolist(),iterations=result.nit,seconds=time.perf_counter()-start,
        no_global_cap_proved=True,global_recovery_proved=False)
    out=HERE/'relaxed_second_upper_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
