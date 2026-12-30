"""Optional long-record initialization with short-prefix completion.

Long records separate spectral lines, but also narrow the frequency basin:
an error dN accumulates phase 2*pi*dN*t. Fit a prefix first, then evaluate
and polish on the full acquisition. Never accept a prefix residual as a
full-record fit or as a parameter-accuracy certificate.
"""
import numpy as np

from .model import DT, LO, HI, vec2pat
from .spectral import extract_speeds
from .angles import nominal_rest, proj_phases
from .solve import _branch_inits, trf
from .separable import trf_separable


def solve18_windowed(pattern, *, frontend='both', prefix_points=200,
                     max_nfev=60, polish_nfev=40, mse_stop=1e-18):
    """Bounded experimental recovery at the existing 20 Hz sample rate.

    Returns (x18, canonical_full_record_masked_mse, route, diagnostics).
    The original solver remains the default API. No true parameters,
    truth-derived masks, or error scores enter candidate selection here.
    nfev budgets apply per candidate/stage, not to the aggregate run.
    """
    y=np.asarray(pattern,dtype=float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<81 or not np.isfinite(y).all():
        raise ValueError('Expected at least 81 finite ordered 2D samples at 20 Hz')
    for name,value in [('prefix_points',prefix_points),('max_nfev',max_nfev),('polish_nfev',polish_nfev)]:
        if not isinstance(value,(int,np.integer)) or value<1:
            raise ValueError(f'{name} must be a positive integer')
    if prefix_points<81 or not np.isfinite(mse_stop) or mse_stop<0:
        raise ValueError('Invalid prefix or numerical stopping threshold')
    if frontend == 'both':
        first=solve18_windowed(y,frontend='pencil',prefix_points=prefix_points,
            max_nfev=max_nfev,polish_nfev=polish_nfev,mse_stop=mse_stop)
        if first[1]<mse_stop:return first
        second=solve18_windowed(y,frontend='fft',prefix_points=prefix_points,
            max_nfev=max_nfev,polish_nfev=polish_nfev,mse_stop=mse_stop)
        chosen=second if second[1]<first[1] else first
        info=dict(chosen[3],frontend_attempts=[dict(frontend='pencil',mse=first[1]),
                                              dict(frontend='fft',mse=second[1])])
        return chosen[0],chosen[1],chosen[2],info
    n=len(y);T=n*DT;p=min(prefix_points,n)
    N,info=extract_speeds(y,DT,frontend=frontend)
    mask=np.asarray(info.get('mask',np.ones(n,bool)))
    prefix=y[:p];pmask=mask[:p]
    if not pmask.any():
        return None,np.inf,'windowed/no-prefix-data',info
    rest=nominal_rest(prefix)
    candidates=[] if N is None else [N]
    candidates.extend(np.asarray(a) for a in info.get('alts',[])[:6])
    best_x=None;best_mse=np.inf;route='windowed/no-candidate';trials=[]
    for index,speeds in enumerate(candidates):
        if len(speeds)!=3 or not np.isfinite(speeds).all() or np.max(abs(speeds))>3.5:
            continue
        phases,amps=proj_phases(prefix,speeds)
        for init,branch in _branch_inits(speeds,phases,amps,rest):
            x,prefix_mse=trf_separable(np.r_[init,rest],prefix.ravel(),np.repeat(pmask,2),LO,HI,
                max_nfev=max_nfev,n_pts=p,time_limit=p*DT)
            mse=float(np.mean((vec2pat(x,n,T)[mask]-y[mask])**2))
            if prefix_mse<1e-10:
                x,mse=trf(x,y.ravel(),np.repeat(mask,2),LO,HI,
                    max_nfev=polish_nfev,n_pts=n,time_limit=T)
            trials.append(dict(candidate=index,branch=branch,prefix_mse=prefix_mse,full_mse=mse))
            if mse<best_mse:
                best_x,best_mse,route=x,mse,f'windowed/{frontend}/candidate{index}{branch}'
            if best_mse<mse_stop:break
        if best_mse<mse_stop:break
    info=dict(info,mask=mask,prefix_points=p,max_nfev=max_nfev,polish_nfev=polish_nfev,
        trials=trials,accepted_numerically=bool(best_mse<mse_stop),
        accuracy_certified=False,sample_interval=DT)
    return best_x,best_mse,route,info
