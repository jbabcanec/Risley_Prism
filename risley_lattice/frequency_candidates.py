"""Experimental enumeration of physical frequencies with staged release.

A Fourier harmonic can also be another prism's fundamental. Do not require
three rank-extending lattice generators when proposing physical prism speeds.
Screen observed triples with frequencies fixed, then release all parameters.
"""
from itertools import combinations
import numpy as np
from scipy.optimize import least_squares

from .model import DT, LO, HI, RG, vec2pat
from .spectral import extract_speeds
from .angles import nominal_rest, proj_phases, angle_init
from .separable import ProjectedResidual, NONLINEAR, trf_separable


def fixed_speed_fit(x0, y, mask, max_nfev=16):
    r=ProjectedResidual(x0,y.ravel(),np.repeat(mask,2),len(y),len(y)*DT)
    q0=x0[NONLINEAR].copy()
    def expand(a):return np.r_[q0[:3],a]
    fit=least_squares(lambda a:r.fun(expand(a)),q0[3:],
        jac=lambda a:r.jac(expand(a))[:,3:],
        bounds=(LO[NONLINEAR[3:]],HI[NONLINEAR[3:]]),
        x_scale=RG[NONLINEAR[3:]],max_nfev=max_nfev,
        ftol=1e-12,gtol=1e-12,xtol=1e-12)
    r.fun(expand(fit.x))
    return r.v.copy(),float(np.mean(r.residual**2))


def solve18_frequency_candidates(pattern, *, max_lines=8, keep=6, screen_nfev=16,
                                  refine_nfev=120, mse_stop=1e-20):
    """Numerical initialization search with a fixed, observation-only budget."""
    y=np.asarray(pattern,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():
        raise ValueError('Expected at least 200 finite ordered samples at 20 Hz')
    for name,value in [('max_lines',max_lines),('keep',keep),('screen_nfev',screen_nfev),('refine_nfev',refine_nfev)]:
        if not isinstance(value,(int,np.integer)) or value<1:raise ValueError(f'Invalid {name}')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid stopping threshold')
    N,info=extract_speeds(y,DT,frontend='fft')
    mask=np.asarray(info.get('mask',np.ones(len(y),bool)),bool)
    mp=mask[:200];yp=y[:200]
    if not mp.any():return None,np.inf,'frequency-candidates/no-prefix-data',info
    lines=np.asarray(info['lines']);amps=np.asarray(info['line_amplitudes'])
    indices=[i for i in np.argsort(-amps) if .1<=abs(lines[i])<=3.5][:max_lines]
    candidates=[] if N is None else [N]
    candidates.extend(info.get('alts',[]))
    candidates.extend(lines[list(ids)] for ids in combinations(indices,3))
    rest=nominal_rest(yp);screen=[];seen=set();failures=[]
    for speeds in candidates:
        speeds=np.asarray(speeds,float)
        if speeds.shape!=(3,) or not np.isfinite(speeds).all() or np.max(abs(speeds))>3.5:continue
        speeds=speeds[np.argsort(-abs(speeds),kind='stable')]
        key=tuple(np.round(speeds,7))
        if key in seen:continue
        seen.add(key)
        phase,amplitude=proj_phases(yp,speeds)
        ax,ay,_=angle_init(speeds,phase,amplitude,rest)
        x0=np.clip(np.r_[speeds,ax,ay,rest],LO,HI)
        try:
            x,cost=fixed_speed_fit(x0,yp,mp,max_nfev=screen_nfev)
            screen.append(dict(x=x,speeds=speeds,mse=cost))
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            failures.append(dict(speeds=speeds.tolist(),reason=str(exc)))
    screen.sort(key=lambda r:r['mse'])
    best=(None,np.inf,'frequency-candidates/no-fit');trials=[]
    for rank,entry in enumerate(screen[:keep]):
        x,mse=trf_separable(entry['x'],yp.ravel(),np.repeat(mp,2),LO,HI,
            max_nfev=refine_nfev,n_pts=200,time_limit=10.)
        full_mse=float(np.mean((vec2pat(x,len(y),len(y)*DT)[mask]-y[mask])**2))
        if mse<1e-7:
            x,full_mse=trf_separable(x,y.ravel(),np.repeat(mask,2),LO,HI,
                max_nfev=refine_nfev,n_pts=len(y),time_limit=len(y)*DT)
        tag=f'frequency-candidates/screen-rank{rank}'
        trials.append(dict(route=tag,screen_mse=entry['mse'],prefix_mse=mse,
            full_mse=full_mse,initial_speeds=entry['speeds'].tolist()))
        if full_mse<best[1]:best=(x,full_mse,tag)
        if best[1]<mse_stop:break
    return *best,dict(info,trials=trials,screen=[dict(speeds=r['speeds'].tolist(),mse=r['mse']) for r in screen],
        screen_failures=failures,accuracy_certified=False)
