"""Experimental split-generator continuation for unresolved frequency clusters."""
import numpy as np
from .model import DT,LO,HI,vec2pat
from .spectral import extract_speeds,is_novel
from .angles import nominal_rest,proj_phases,angle_init
from .relations import repeated_speed_maps,fit_speed_relation
from .separable import trf_separable


def solve18_clusters(pattern, *, screen_nfev=60, refine_nfev=180, keep=4):
    """Fit a repeated generator, release its splitting on a short record.

    Two physical fundamentals can occupy one resolved spectral cluster. A
    repeated-frequency fit provides a low-dimensional starting hypothesis;
    signed splitting proposals are released before full-record verification.
    """
    y=np.asarray(pattern,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():
        raise ValueError('Expected at least 200 finite ordered samples at 20 Hz')
    for name,value in [('screen_nfev',screen_nfev),('refine_nfev',refine_nfev),('keep',keep)]:
        if not isinstance(value,(int,np.integer)) or value<1:raise ValueError(f'Invalid {name}')
    _,info=extract_speeds(y,DT,frontend='fft')
    lines=np.asarray(info['lines']);amps=np.asarray(info['line_amplitudes']);selected=[]
    for i in np.argsort(-amps):
        if .1<=abs(lines[i])<=3.5 and is_novel(lines[i],selected):selected.append(float(lines[i]))
        if len(selected)==2:break
    if len(selected)<2:return None,np.inf,'clusters/no-two-generators',info
    mask=np.asarray(info.get('mask',np.ones(len(y),bool)),bool);yp=y[:200];mp=mask[:200]
    if not mp.any():return None,np.inf,'clusters/no-prefix-data',info
    rest=nominal_rest(yp);screens=[];errors=[];trials=[]
    for B,pair,tag in repeated_speed_maps(selected):
        speeds=B@selected;phase,amp=proj_phases(yp,speeds)
        ax,ay,_=angle_init(speeds,phase,amp,rest)
        opposite=np.sign(speeds[pair[0]])!=np.sign(speeds[pair[1]])
        allocations=[(1.,.5),(2.,.5)] if opposite else [(1.,.25),(1.,.75),(2.,.5),(1.,.5)]
        for scale,share in allocations:
            tilts=ax.copy();tilts[pair[0]]*=scale*share;tilts[pair[1]]*=scale*(1-share)
            x0=np.clip(np.r_[speeds,tilts,ay,rest],LO,HI)
            try:
                x,cost,_=fit_speed_relation(x0,yp,B,mask=mp,max_nfev=screen_nfev)
                screens.append(dict(x=x,cost=cost,pair=pair,tag=f'{tag}/scale{scale}/share{share}'))
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:errors.append(str(exc))
    screens.sort(key=lambda a:a['cost']);best=(None,np.inf,'clusters/no-fit')
    T=len(y)*DT
    for rank,s in enumerate(screens[:keep]):
        for split in (0.,.25/T,-.25/T):
            x=s['x'].copy();i,j=s['pair']
            x[i]+=np.sign(x[i])*split;x[j]-=np.sign(x[j])*split
            x=np.clip(x,LO,HI)
            x,cost=trf_separable(x,yp.ravel(),np.repeat(mp,2),LO,HI,
                max_nfev=refine_nfev,n_pts=200,time_limit=10.)
            full=float(np.mean((vec2pat(x,len(y),T)[mask]-y[mask])**2))
            if cost<1e-6:
                x,full=trf_separable(x,y.ravel(),np.repeat(mask,2),LO,HI,
                    max_nfev=min(refine_nfev,100),n_pts=len(y),time_limit=T)
            tag=f'clusters/{s["tag"]}/rank{rank}/split{split}'
            trials.append(dict(route=tag,prefix_mse=cost,full_mse=full))
            if full<best[1]:best=(x,full,tag)
            if full<1e-20:
                return *best,dict(info,trials=trials,generators=selected,accuracy_certified=False)
    return *best,dict(info,trials=trials,generators=selected,screen_errors=errors,accuracy_certified=False)
