"""Experimental observation-only recovery ladder for the archived hard tail.

This combines bounded candidate searches; it is not a complete/global inverse
algorithm. Numerical acceptance and deterministic parameter accuracy remain
separate. Existing default solver behavior is unchanged.
"""
import time
import numpy as np
from .model import DT,LO,HI,vec2pat
from .frequency_candidates import solve18_frequency_candidates
from .clusters import solve18_clusters
from .precision import polish_extended
from .glass_search import polish_glass_grid
from .fmodel import forward_point
from .ivx import MarginError


def _rest_starts(x0,y):
    """Bounded glass/distance restart proposals for a near repeated-speed fit."""
    from .angles import nominal_rest,proj_phases,angle_init
    from .relations import fit_speed_relation
    x0=np.asarray(x0);speeds=x0[:3]
    i,j=min(((i,j) for i in range(3) for j in range(i+1,3)),
        key=lambda p:abs(abs(speeds[p[0]])-abs(speeds[p[1]])))
    if abs(abs(speeds[i])-abs(speeds[j]))>.02:return
    k=next(z for z in range(3) if z not in (i,j))
    B=np.zeros((3,2));B[k,0]=1;B[i,1]=1;B[j,1]=np.sign(speeds[i]*speeds[j])
    phase,amp=proj_phases(y[:200],speeds)
    for ng in (1.35,1.55,1.75):
        for dw in (80.,175.):
            rest=nominal_rest(y[:200]);rest[:3]=ng;rest[3]=dw
            length=6+9+2*rest[4]+dw
            rest[5:7]=np.clip(np.rad2deg(np.arctan(y[:200].mean(0)/length)),-24,24)
            ax,ay,_=angle_init(speeds,phase,amp,rest)
            x=np.clip(np.r_[speeds,ax,ay,rest],LO,HI)
            x,_,_=fit_speed_relation(x,y[:200],B,max_nfev=1000)
            x,_,_=fit_speed_relation(x,y,B,max_nfev=300)
            yield x,f'rest/glass{ng}/distance{dw}'


def solve18_recovery_ladder(pattern, *, initial=None, mse_stop=1e-22):
    """Try frequency, cluster and weak-amplitude hypotheses; verify all samples.

    Optional `initial` is a previous estimate, never a known simulation truth.
    Return x, unmasked canonical MSE, route, and stage/physical diagnostics.
    This is a noiseless research protocol at the existing 20 Hz sampling rate.
    """
    y=np.asarray(pattern,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():
        raise ValueError('Expected at least 200 finite ordered samples at 20 Hz')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid MSE threshold')
    n=len(y);T=n*DT;best=None;score=np.inf;route='no-candidate';stages=[];margins=None
    def consider(x,tag,start):
        nonlocal best,score,route,margins
        rec=dict(stage=tag,seconds=time.perf_counter()-start)
        if x is None:rec['reason']='No candidate';stages.append(rec);return
        residual=vec2pat(x,n,T)-y;mse=float(np.mean(residual**2));rec['unmasked_mse']=mse
        try:
            _,_,physical=forward_point(x,n,T)
            rec['physical']='certified_admissible'
            if mse<score:best,score,route,margins=np.asarray(x).copy(),mse,tag,physical
        except MarginError as exc:
            rec['physical']='refused';rec['reason']=str(exc)
        stages.append(rec)
    def result():return best,score,route,dict(stages=stages,all_samples=True,
        physical_margins=margins,accepted_numerically=bool(score<mse_stop),accuracy_certified=False)
    if initial is not None:
        x=np.asarray(initial,float)
        if x.shape!=(18,) or not np.isfinite(x).all() or np.any(x<LO) or np.any(x>HI):raise ValueError('Invalid initial estimate')
        consider(x,'saved',time.perf_counter())
        start=time.perf_counter();x,_,_=polish_extended(x,y);consider(x,'saved/extended',start)
        if score<mse_stop:return result()
    for tag,solver in [('frequencies',lambda:solve18_frequency_candidates(y)),
                       ('clusters',lambda:solve18_clusters(y)),
                       ('weak-lines',lambda:solve18_frequency_candidates(y,max_lines=12,keep=20,refine_nfev=200))]:
        start=time.perf_counter()
        try:
            x,_,_,_=solver();consider(x,tag,start)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            stages.append(dict(stage=tag,reason=str(exc),seconds=time.perf_counter()-start))
        if score<mse_stop:return result()
    if best is not None and score<1e-4:
        start=time.perf_counter();x,_,_=polish_extended(best,y);consider(x,'extended',start)
        if score<mse_stop:return result()
        start=time.perf_counter();x,_,_=polish_glass_grid(best,y,mse_stop=mse_stop);consider(x,'glass-grid',start)
        if score<mse_stop:return result()
        start=time.perf_counter()
        try:
            for x,tag in _rest_starts(best.copy(),y):
                consider(x,tag,start);start=time.perf_counter()
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            stages.append(dict(stage='rest',reason=str(exc)))
        start=time.perf_counter();x,_,_=polish_glass_grid(best,y,mse_stop=mse_stop);consider(x,'rest/glass-grid',start)
    return result()
