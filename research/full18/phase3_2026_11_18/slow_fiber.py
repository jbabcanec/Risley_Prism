"""Bounded optical search along weak directions of short-arc moment maps."""

from itertools import permutations

import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import qmc


def bounded_step(j,r,lo,hi):
    """Scale the right hand side so the BVLS stop test resolves small motions."""
    size = max(1e-14,max(abs(r)))
    step = lsq_linear(j,-r/size,bounds=(lo/size,hi/size),method="bvls",tol=5e-13,max_iter=80)
    return step.x*size


def batch_newton(model,seeds,lo,hi,*,iterations=100,strong=12):
    x = np.asarray(seeds).copy()
    width = model.width.copy()
    # Per-axis range is just a local metric: its zero does not remove coordinates.
    radius = np.full(len(x),.032)
    alive = np.ones(len(x),bool)
    def directions(points,j,r,size):
        low=np.maximum((lo-points)/width,-size[:,None])
        high=np.minimum((hi-points)/width,size[:,None])
        return np.array([bounded_step(a,b,c,d) for a,b,c,d in zip(j,r,low,high)])
    for _ in range(iterations):
        ids=np.flatnonzero(alive)
        if not len(ids):
            break
        p=x[ids]
        r=model.values(p)[:,:24]
        jac=model.derivative(p)[:,:24]
        weight=1/np.maximum(np.linalg.norm(jac,axis=2),1e-8)**.4
        cost=np.linalg.norm(weight*r,axis=1)
        delta=directions(p,jac*weight[:,:,None],r*weight,radius[ids])
        target=(r+np.einsum("nti,ni->nt",jac,delta))[:,:strong]
        trial=np.clip(p+width*delta,lo,hi)
        correct=np.arange(len(p))
        for _ in range(7):
            if not len(correct):
                break
            a=trial[correct]
            error=model.values(a)[:,:strong]-target[correct]
            active=np.flatnonzero(np.max(abs(error),axis=1)>2e-13)
            if not len(active):
                break
            correct=correct[active]; a=a[active]; error=error[active]
            j=model.derivative(a)[:,:strong]
            fix=directions(a,j,error,np.minimum(.12,radius[ids[correct]]))
            b=np.clip(a+width*fix,lo,hi)
            new=model.values(b)[:,:strong]-target[correct]
            use=np.max(abs(new),axis=1)<np.max(abs(error),axis=1)
            trial[correct[use]]=b[use]
            correct=correct[use]
        better=np.linalg.norm(weight*model.values(trial)[:,:24],axis=1)<cost
        x[ids[better]]=trial[better]
        radius[ids[better]]=np.minimum(.2,radius[ids[better]]*1.55)
        radius[ids[~better]]/=3.
        alive[ids]=((radius[ids]>2e-9)&(np.max(abs(model.values(x[ids])),axis=1)>1.5e-11))
    return x


def optical_neighbors(model,initial,low,high,n,seed):
    """Move materials, rotor order and phase while retaining the paraxial moments."""
    from scipy.linalg import null_space
    rng=qmc.Sobol(18,scramble=True,seed=seed)
    draws=2*rng.random_base2((n-1).bit_length())[:n]-1
    center=np.asarray(initial)
    jac=model.derivative(center)[:,:10]
    orderings=list(permutations(range(3)))
    out=[]
    for i,v in enumerate(draws):
        k=i%len(center)
        x=center[k].copy()
        p=np.array(orderings[(i//len(center))%6])
        if i%3==0:
            basis=null_space(jac[k]/np.maximum(1e-14,np.linalg.norm(jac[k],axis=1,keepdims=True)))
            direction=basis@(basis.T@v)
            mode=(i//3)%3
            x+=model.width*direction*(.05,.15,.4)[mode]
        else:
            g,d=x[13],x[12]
            lever=d+np.arange(2,-1,-1)*(g+3)
            amp=x[3:6]*(x[9:12]-1)*lever
            offset=x[16:]+x[14:16]*(6+sum(3/x[9:12])+2*g+d)
            amount=(.35,.8)[i%2]
            x[9:14]=np.clip(x[9:14]+v[9:14]*amount*(high-low)[9:14],low[9:14],high[9:14])
            x[16:]=np.clip(x[16:]+v[16:]*(high-low)[16:]*amount,low[16:],high[16:])
            x[:3]=x[:3][p]
            x[6:9]=x[6:9][p]
            lever=x[12]+np.arange(2,-1,-1)*(x[13]+3)
            x[3:6]=amp[p]/(x[9:12]-1)/lever
            x[14:16]=(offset-x[16:])/(6+sum(3/x[9:12])+2*x[13]+x[12])
        out.append(np.clip(x,low+1e-12,high-1e-12))
    return np.array(out)
