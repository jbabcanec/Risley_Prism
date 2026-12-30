"""Experimental coincident-generator initialization from observed lines.

Distinct physical prisms need not supply independent frequency generators.
Enumerate repetitions of two observed generators, then use exact nonlinear
physics to separate their parameters. No claim of global recovery is made.
"""
import numpy as np

from .model import DT, LO, HI, vec2pat
from .spectral import extract_speeds, is_novel
from .angles import angle_init, nominal_rest, proj_phases
from .separable import trf_separable


def solve18_collision(pattern, *, max_nfev=100, mse_stop=1e-18):
    """Blind, bounded repeated-speed proposal stage on 20 Hz observations."""
    y=np.asarray(pattern,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():
        raise ValueError('Expected at least 200 finite ordered samples at 20 Hz')
    if not isinstance(max_nfev,(int,np.integer)) or max_nfev<1:
        raise ValueError('max_nfev must be a positive integer')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:
        raise ValueError('mse_stop must be finite and nonnegative')
    _,info=extract_speeds(y,DT,frontend='fft')
    lines=np.asarray(info['lines']);amps=np.asarray(info['line_amplitudes'])
    indices=[i for i in np.argsort(-amps) if .1<=abs(lines[i])<=3.5]
    selected=[]
    for i in indices:
        if is_novel(lines[i],selected):selected.append(float(lines[i]))
        if len(selected)==2:break
    if len(selected)<2:return None,np.inf,'collision/no-two-generators',info
    mask=np.asarray(info.get('mask',np.ones(len(y),bool)))
    yp=y[:200];mp=mask[:200];rest=nominal_rest(yp);n=len(y);T=n*DT
    if not mp.any():return None,np.inf,'collision/no-prefix-data',info
    best=(None,np.inf,'collision/no-fit');trials=[]
    for repeat in [1,0]:
        for sign in [1.,-1.]:
            raw=np.array([selected[0],selected[1],sign*selected[repeat]])
            speeds=raw[np.argsort(-abs(raw),kind='stable')]
            pair=np.where(abs(speeds)==abs(selected[repeat]))[0]
            phases,amplitudes=proj_phases(yp,speeds)
            ax,ay,_=angle_init(speeds,phases,amplitudes,rest)
            splits=[(1.,.25),(1.,.75),(2.,.5),(1.,.5)] if sign==1 else [(1.,.5),(2.,.25),(2.,.75)]
            for scale,share in splits:
                tilts=ax.copy()
                tilts[pair[0]]*=scale*share
                tilts[pair[1]]*=scale*(1-share)
                x0=np.clip(np.r_[speeds,tilts,ay,rest],LO,HI)
                x,prefix_mse=trf_separable(x0,yp.ravel(),np.repeat(mp,2),LO,HI,
                    max_nfev=max_nfev,n_pts=200,time_limit=10.)
                mse=float(np.mean((vec2pat(x,n,T)[mask]-y[mask])**2))
                if prefix_mse<1e-8:
                    x,mse=trf_separable(x,y.ravel(),np.repeat(mask,2),LO,HI,
                        max_nfev=min(max_nfev,60),n_pts=n,time_limit=T)
                tag=f'collision/repeat{repeat}/sign{sign}/scale{scale}/share{share}'
                trials.append(dict(route=tag,prefix_mse=prefix_mse,full_mse=mse))
                if mse<best[1]:best=(x,mse,tag)
                if best[1]<mse_stop:break
            if best[1]<mse_stop:break
        if best[1]<mse_stop:break
    return *best,dict(info,mask=mask,collision_generators=selected,collision_trials=trials,
        accepted_numerically=bool(best[1]<mse_stop),accuracy_certified=False)
