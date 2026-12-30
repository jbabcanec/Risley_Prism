"""Frozen campaign policy combining global proposals with near-fit repairs."""
import time
import numpy as np
from .model import DT,LO,HI,vec2pat
from .fmodel import forward_point
from .ivx import MarginError
from .gains import polish_gains
from .precision import polish_extended
from .residual_recovery import polish_residual_frequencies
from .weak_collision import split_weak_prism
from .recovery_ladder import solve18_recovery_ladder


def recover_campaign(pattern, *, initial=None, mse_stop=1e-23):
    """Observation-only policy; simulation truth is not a function argument.

    Every candidate is ranked by the canonical unmasked residual. A physical
    interval check is required before numerical acceptance. No residual cutoff
    is represented as a parameter-accuracy certificate.
    """
    y=np.asarray(pattern,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():raise ValueError('Invalid observations')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid stopping threshold')
    best=None;score=np.inf;route='no-candidate';stages=[];margins=None
    def consider(x,tag,start):
        nonlocal best,score,route,margins
        rec=dict(stage=tag,seconds=time.perf_counter()-start)
        if x is None:rec['reason']='No candidate';stages.append(rec);return
        mse=float(np.mean((vec2pat(x,len(y),len(y)*DT)-y)**2));rec['mse']=mse
        try:
            _,_,margins0=forward_point(x,len(y),len(y)*DT)
            rec['physical']='certified_admissible'
            if mse<score:best,score,route,margins=np.asarray(x).copy(),mse,tag,margins0
        except MarginError as exc:rec.update(physical='refused',reason=str(exc))
        stages.append(rec)
    def result():return best,score,dict(route=route,stages=stages,physical_margins=margins,
        all_samples=True,accepted_numerically=score<mse_stop,accuracy_certified=False)
    if initial is not None:
        x=np.asarray(initial,float)
        if x.shape!=(18,) or not np.isfinite(x).all() or np.any(x<LO) or np.any(x>HI):raise ValueError('Invalid starting estimate')
        consider(x,'archive',time.perf_counter())
    if best is not None and score<1e-6:
        for tag,solver in [('gain-coordinates',polish_gains),('extended-prefix',polish_extended),
                           ('residual-frequencies',polish_residual_frequencies),('small-share-collision',split_weak_prism)]:
            start=time.perf_counter()
            try:x,_,_=solver(best,y);consider(x,tag,start)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:stages.append(dict(stage=tag,reason=str(exc)))
            if score<mse_stop:return result()
    start=time.perf_counter()
    x,_,tag,info=solve18_recovery_ladder(y,mse_stop=mse_stop)
    consider(x,'ladder/'+tag,start);stages.append(dict(stage='ladder-details',details=info))
    if score<mse_stop:return result()
    if best is not None:
        for tag,solver in [('final-gain',polish_gains),('final-residual',polish_residual_frequencies),
                           ('final-small-share',split_weak_prism)]:
            start=time.perf_counter()
            try:x,_,_=solver(best,y);consider(x,tag,start)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:stages.append(dict(stage=tag,reason=str(exc)))
            if score<mse_stop:return result()
    return result()
