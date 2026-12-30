"""At most 24 structured floating rival proposals for the fixed full18 witness.

This is a bounded falsification attempt, never a global exclusion proof.
The exact coupled optical circuit, native prior, witness and ideal sample
clock are unchanged. Analytic first derivatives accelerate local proposal
refinement. A close rival must subsequently be checked independently with
outward arithmetic. The frozen October 12 certificate is read-only.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parent
CERT=ROOT.parent.parent/'continuation_2026_10_12'/'curvature_certificate'
sys.path.insert(0,str(CERT))
from optical_float import center,COORDS,optical as reference_optical

D=18;K=200;ETA=1e-8
LO=np.array([-3.5]*3+[-18.]*6+[1.3]*3+[-25.]*2+[-5.]*2+[2.,50.])
HI=np.array([3.5]*3+[18.]*6+[1.8]*3+[25.]*2+[5.]*2+[15.,200.])


class Dual:
    def __init__(self,v,g=None):
        self.v=np.broadcast_to(np.asarray(v,dtype=float),(K,))
        self.g=np.zeros((K,D)) if g is None else g
    @classmethod
    def var(cls,v,i):
        q=cls(v);q.g[:,i]=1
        return q
    def __add__(self,o):
        if not isinstance(o,Dual):return Dual(self.v+o,self.g)
        return Dual(self.v+o.v,self.g+o.g)
    __radd__=__add__
    def __neg__(self):return Dual(-self.v,-self.g)
    def __sub__(self,o):return self+-o
    def __rsub__(self,o):return -self+o
    def __mul__(self,o):
        if not isinstance(o,Dual):
            q=np.broadcast_to(np.asarray(o),(K,))
            return Dual(self.v*q,self.g*q[:,None])
        return Dual(self.v*o.v,self.g*o.v[:,None]+o.g*self.v[:,None])
    __rmul__=__mul__
    def __pow__(self,k):return Dual(self.v**k,self.g*(k*self.v**(k-1))[:,None])
    def __truediv__(self,o):return self*(o**-1 if isinstance(o,Dual) else 1/o)
    def __rtruediv__(self,o):return self**-1*o
    def sin(self):return Dual(np.sin(self.v),self.g*np.cos(self.v)[:,None])
    def cos(self):return Dual(np.cos(self.v),-self.g*np.sin(self.v)[:,None])
    def tan(self):
        t=np.tan(self.v)
        return Dual(t,self.g*(1+t*t)[:,None])


def forward(theta):
    """Exact-form native forward/Jacobian with floating physical-guard checks."""
    p0=[Dual.var(v,i) for i,v in enumerate(theta)]
    N=p0[:3];w=[v*np.pi/180 for v in p0[3:6]]
    phi=[v*np.pi/180 for v in p0[6:9]];n=p0[9:12]
    t=[(v*np.pi/180).tan() for v in p0[12:14]]
    b=p0[14:16];g,d=p0[16:18];rho=sum(v*v for v in t)
    Q=1+rho;nsq=[v*v for v in n]
    X=t[:];p=[b[a]+6*t[a] for a in range(2)]
    times=np.arange(K)/20;guards={}
    def require(name,v):
        a=v.v if isinstance(v,Dual) else np.asarray(v)
        minimum=float(np.min(a));guards[name]=min(guards.get(name,np.inf),minimum)
        if not np.all(np.isfinite(a)) or minimum<=1e-12:
            raise ArithmeticError(f'{name}={minimum}')
    incoming_Z=1.
    for j in range(3):
        ang=N[j]*(2*np.pi*times)+phi[j]
        e=w[j].sin();sqden=1-e*e
        require('wedge_sqrt_radicand',sqden)
        require('incoming_air_axial_scaled',incoming_Z)
        tilt=e/sqden**.5;u=[tilt*ang.cos(),tilt*ang.sin()];Dj=1/sqden
        rad=nsq[j]+(nsq[j]-1)*rho if j==0 else nsq[j]*Q-sum(v*v for v in X)
        require('glass_radicand_scaled',rad)
        H=rad**.5;P=H-sum(u[a]*X[a] for a in range(2))
        require('incoming_normal_scaled_numerator',P)
        delta=P*P-Dj*(nsq[j]-1)*Q
        require('exit_discriminant_scaled',delta)
        E=delta**.5;c=(nsq[j]-1)*Q/(P+E)
        Z=H-c;Xn=[X[a]+u[a]*c for a in range(2)]
        require('outgoing_axial_scaled',Z)
        require('outgoing_normal_scaled_numerator',E)
        A=3+sum(u[a]*p[a] for a in range(2))
        require('internal_traversal_numerator',A)
        pe=[p[a]+X[a]*A/P for a in range(2)]
        ell=g if j<2 else d
        ext=ell-sum(u[a]*pe[a] for a in range(2))
        require('external_axial_travel',ext)
        require('exit_intersection_denominator',P/H)
        p=[pe[a]+Xn[a]*ext/Z for a in range(2)];X=Xn;incoming_Z=Z
    return (np.stack([v.v for v in p],axis=1).reshape(400),
            np.stack([v.g for v in p],axis=1).reshape(400,D),guards)


def seeds():
    theta=center();result=[]
    for perm in itertools.permutations(range(3)):
        if perm==(0,1,2):continue
        x=theta.copy()
        for start in (0,3,6,9):x[start:start+3]=theta[start+np.array(perm)]
        result.append(('prism_permutation_'+''.join(str(k+1) for k in perm),x))
    for signs in itertools.product((-1,1),repeat=3):
        if signs==(1,1,1):continue
        x=theta.copy();x[:3]*=signs
        result.append(('speed_signs_'+''.join('p' if v>0 else 'm' for v in signs),x))
    for k,factor in [(0,.5),(1,.5),(2,.5),(0,2.),(1,2.)]:
        x=theta.copy();x[k]*=factor
        result.append((f'speed_{k+1}_times_{factor:g}',x))
    alternatives=[(0,theta[1]-theta[0]),(0,theta[1]+theta[0]),
                  (1,theta[1]-theta[0]),(1,theta[1]+theta[0]),
                  (2,theta[2]-theta[1]),(2,theta[2]+theta[1]),
                  (2,theta[2]-theta[0])]
    for k,value in alternatives:
        x=theta.copy();x[k]=value
        result.append((f'lattice_speed_{k+1}_{value:g}',x))
    assert len(result)==24
    assert all(np.all(x>LO)&np.all(x<HI) for _,x in result)
    return result


def run(max_nfev=900,limit=24):
    assert 1<=limit<=24
    start=time.perf_counter();theta0=center();target,J0,guards0=forward(theta0)
    Fref,Jref,_=reference_optical(theta0)
    parity={'value_max_abs':float(np.max(abs(target-Fref))),
            'native_jacobian_max_abs':float(np.max(abs(J0-Jref/.001)))}
    assert parity['value_max_abs']<1e-11 and parity['native_jacobian_max_abs']<1e-8
    out={'schema':'bounded-structural-rivals-v1',
         'scope':'At most 24 floating local-refinement proposals; no global exclusion or existence claim',
         'coordinate_order':COORDS,'prior_lower':LO.tolist(),'prior_upper':HI.tolist(),
         'center':theta0.tolist(),'eta':ETA,'sample_times':'exact k/20, k=0,...,199, evaluated in floating proposals',
         'target':'F of the same exact witness; this proposer uses its floating evaluation',
         'proposal_domain_policy':'Invalid physical trial steps get a large auxiliary penalty and are rejected; final candidates are evaluated with the exact-form physical circuit',
         'parity_with_preserved_continuation_float_model':parity,
         'center_guard_minima':guards0,'max_initializations':24,'requested_initializations':limit,
         'max_nfev_per_refinement':max_nfev,'results':[],
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for index,(label,seed) in enumerate(seeds()[:limit]):
        begun=time.perf_counter();cache={};invalid=0
        def evaluate(x):
            nonlocal invalid
            if 'x' in cache and np.array_equal(x,cache['x']):return cache['r'],cache['J']
            try:
                F,J,_=forward(x);residual=F-target
            except (ArithmeticError,FloatingPointError,ValueError):
                invalid+=1;residual=np.full(400,1e6);J=np.zeros((400,18))
            cache.update(x=x.copy(),r=residual,J=J)
            return residual,J
        initial,_,initial_guards=forward(seed)
        opt=least_squares(lambda x:evaluate(x)[0],seed,jac=lambda x:evaluate(x)[1],
                          bounds=(LO,HI),method='trf',x_scale='jac',
                          ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=max_nfev)
        final,J,guards=forward(opt.x);residual=final-target
        delta=opt.x-theta0;outside=float(np.max(abs(delta)))>.001
        row={'index':index,'label':label,'initial':seed.tolist(),'candidate':opt.x.tolist(),
             'initial_residual_inf':float(np.max(abs(initial-target))),
             'residual_inf':float(np.max(abs(residual))),
             'residual_l2':float(np.linalg.norm(residual)),
             'outside_certified_box':outside,'max_native_displacement':float(np.max(abs(delta))),
             'floating_rival_proposal':outside and float(np.max(abs(residual)))<=ETA,
             'physical_guard_minima':guards,
             'prior_min_slack':float(np.min(np.r_[opt.x-LO,HI-opt.x])),
             'nfev':int(opt.nfev),'njev':int(opt.njev),'optimizer_status':int(opt.status),
             'optimality':float(opt.optimality),'invalid_trial_evaluations':invalid,
             'elapsed_seconds':time.perf_counter()-begun}
        out['results'].append(row);out['elapsed_seconds']=time.perf_counter()-start
        (ROOT/'structural_rivals_results.json').write_text(json.dumps(out,indent=2)+'\n')
        print(label,'residual_inf',row['residual_inf'],'outside',outside,'rival',row['floating_rival_proposal'],
              'nfev',opt.nfev,'seconds',round(row['elapsed_seconds'],2),flush=True)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--max-nfev',type=int,default=900)
    ap.add_argument('--limit',type=int,default=24)
    args=ap.parse_args();run(args.max_nfev,args.limit)
