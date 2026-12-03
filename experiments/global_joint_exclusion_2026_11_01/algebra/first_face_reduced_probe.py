"""Numerical guide for the seven-dimensional first-face sign certificate."""
from pathlib import Path
import json
from monotonicity_probe import np
from scipy.optimize import differential_evolution


def stage(x,s,n):
    B=np.sqrt(n*n-x*x);c=np.sqrt(1-s*s);q=c*x+s*B;D=c*B-s*x
    if abs(q)>=1:return None
    E=np.sqrt(1-q*q);u=c*q-s*E;v=s*q+c*E
    if v<=0:return None
    A=B*E/(v*D);C=B*(s*D+q*E*v)/(D*D)
    J=s*(n*n*E*E*v/(D**3)-B/D);R=3*n*n*E*E*v/(B*D*D)
    K=A*A*v**3/(1-x*x)**1.5
    return dict(B=B,u=u,v=v,A=A,C=C,J=J,R=R,K=K,T=u/v,glass=x/B)


def lower(z):
    x,s1,n1,s2,n2,s3,n3=z
    r1=stage(x,s1,n1)
    if r1 is None:return 1e9
    r2=stage(r1['u'],s2,n2)
    if r2 is None:return 1e9
    r3=stage(r2['u'],s3,n3)
    if r3 is None:return 1e9
    M2=r2['J']*r1['A']-r2['K']*r1['C']
    L2=r2['K']+r2['J']*r1['T']+1
    M=r3['K']*M2+r3['J']*r2['A']*r1['A']
    L=r3['K']*L2+r3['J']*(r2['A']*r1['T']+r2['T'])
    constant=3*(r3['K']*r2['J']+r3['J']*r2['A'])*r2['glass']+r3['K']*r2['R']+3*r3['J']*r3['glass']+r3['R']
    return 50-5*abs(M)+M*(6*x/np.sqrt(1-x*x)+3*r1['glass'])+(2 if L>=0 else 15)*L+constant


def main():
    cap=np.sin(np.pi/10);beam=np.sin(np.deg2rad(25))
    bounds=[(0,beam),(-cap,cap),(1.3,1.8),(-cap,cap),(1.3,1.8),(-cap,cap),(1.3,1.8)]
    r=differential_evolution(lower,bounds,seed=20261101,popsize=24,maxiter=350,tol=1e-9,polish=False)
    report=dict(status='diagnostic_only',minimum=float(r.fun),parameters=r.x.tolist(),
        parameter_order=['beam_sine','s1','n1','s2','n2','s3','n3'],nfev=r.nfev,
        quantity='H3=(dP3/dx3)*v3^3 for a first-face perturbation; exact minimization over source/gap/distance endpoints',
        global_monotonicity_proved=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
