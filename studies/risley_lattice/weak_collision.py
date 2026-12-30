"""Split a fitted strong prism into a strong/weak coincident pair."""
import numpy as np
from .model import DT,LO,HI,vec2pat,canon
from .gains import polish_gains


def split_weak_prism(x0,pattern,*,max_nfev=1000,mse_stop=1e-23):
    """Observation-only small-share hypotheses for a nearly invisible prism.

    The smallest fitted deflection is reassigned an existing signed generator.
    Both physical share allocations and phase offsets are searched. Each
    candidate is refitted with the original nonlinear forward model.
    """
    y=np.asarray(pattern,float);x0=np.asarray(x0,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():raise ValueError('Invalid data')
    if x0.shape!=(18,) or not np.isfinite(x0).all() or np.any(x0<LO) or np.any(x0>HI):raise ValueError('Invalid estimate')
    if not isinstance(max_nfev,(int,np.integer)) or max_nfev<1:raise ValueError('Invalid budget')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid stopping threshold')
    gains=(x0[9:12]-1)*np.tan(np.deg2rad(x0[3:6]));weak=int(np.argmin(abs(gains)))
    others=sorted([i for i in range(3) if i!=weak],key=lambda i:abs(x0[i]))
    best=x0.copy();score=float(np.mean((vec2pat(best,len(y),len(y)*DT)-y)**2));trials=[]
    for strong in others:
        for share in (.01,.99,.1,.9):
            for phase_shift in (0.,-8.,8.):
                x=x0.copy();x[weak]=x[strong]
                total=gains[strong]
                x[3+weak]=np.rad2deg(np.arctan(share*total/(x[9+weak]-1)))
                x[3+strong]=np.rad2deg(np.arctan((1-share)*total/(x[9+strong]-1)))
                x[6+weak]=np.clip(x[6+strong]+phase_shift,-18,18)
                x=canon(np.clip(x,LO,HI))
                x,mse,info=polish_gains(x,y,max_nfev=max_nfev)
                trials.append(dict(strong=strong,share=share,phase_shift=phase_shift,mse=mse,nfev=info['nfev']))
                if mse<score:best,score=x,mse
                if score<mse_stop:return best,score,dict(trials=trials,accuracy_certified=False)
    return best,score,dict(trials=trials,accuracy_certified=False)
