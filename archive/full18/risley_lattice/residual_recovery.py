"""Recover a weak missing fundamental from the residual of a near fit."""
import numpy as np
from .model import DT,LO,HI,vec2pat,canon
from .spectral import fft_lines
from .angles import proj_phases,angle_init
from .precision import polish_extended


def polish_residual_frequencies(x0, pattern, *, max_lines=6, mse_stop=1e-23):
    """Replace weak-prism speed proposals using residual spectral lines.

    Canonical sorting is an initialization convention, not an assumed symmetry.
    Every reordered hypothesis is refitted and checked against the full data.
    """
    y=np.asarray(pattern,float);x0=np.asarray(x0,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():raise ValueError('Invalid observations')
    if x0.shape!=(18,) or not np.isfinite(x0).all() or np.any(x0<LO) or np.any(x0>HI):raise ValueError('Invalid starting estimate')
    if not isinstance(max_lines,(int,np.integer)) or max_lines<1:raise ValueError('Invalid line budget')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid MSE threshold')
    n=len(y);T=n*DT;residual=y-vec2pat(x0,n,T);z=residual[:,0]+1j*residual[:,1]
    lines,amps=fft_lines(z,DT)
    candidates=[float(lines[i]) for i in np.argsort(-abs(amps)) if .1<=abs(lines[i])<=3.5][:max_lines]
    weak=np.argsort(abs(np.tan(np.deg2rad(x0[3:6]))*(x0[9:12]-1)))[:2]
    best=x0.copy();score=float(np.mean(residual**2));trials=[]
    for j in weak:
        for f in candidates:
            x=x0.copy();x[j]=f
            phase,amplitude=proj_phases(residual,x[:3])
            ax,ay,_=angle_init(x[:3],phase,amplitude,x[9:])
            x[3+j]=ax[j];x[6+j]=ay[j];x=canon(np.clip(x,LO,HI))
            x,mse,info=polish_extended(x,y,max_nfev=1000)
            trials.append(dict(prism=int(j),frequency=f,mse=mse,nfev=info['nfev']))
            if mse<score:best,score=x,mse
            if score<mse_stop:return best,score,dict(trials=trials,accuracy_certified=False)
    return best,score,dict(trials=trials,accuracy_certified=False)
