"""Optional bounded glass-index restart for weakly determined near fits."""
from itertools import product
import numpy as np
from .model import DT,LO,HI,vec2pat
from .precision import polish_extended


def polish_glass_grid(x0, pattern, *, max_nfev=1600, mse_stop=1e-24):
    """Try eight fixed glass starts, preserving paraxial deflection products.

    The compensation is only an initialization heuristic. Canonical full-record
    residuals rank candidates; this does not certify parameter accuracy.
    """
    y=np.asarray(pattern,float);x0=np.asarray(x0,float)
    if y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(y).all() or len(y)<200:
        raise ValueError('Expected at least 200 finite ordered samples')
    if x0.shape!=(18,) or not np.isfinite(x0).all() or np.any(x0<LO) or np.any(x0>HI):
        raise ValueError('Expected initial parameters inside the box')
    if not isinstance(max_nfev,(int,np.integer)) or max_nfev<1:raise ValueError('Invalid iteration budget')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid stopping threshold')
    mse=float(np.mean((vec2pat(x0,len(y),len(y)*DT)-y)**2))
    best=x0.copy();trials=[]
    for g in product((1.35,1.65),repeat=3):
        x=x0.copy();x[9:12]=g
        x[3:6]=np.rad2deg(np.arctan(np.tan(np.deg2rad(x0[3:6]))*(x0[9:12]-1)/(x[9:12]-1)))
        x=np.clip(x,LO,HI)
        try:
            x,score,info=polish_extended(x,y,max_nfev=max_nfev)
            trials.append(dict(glass_start=list(g),mse=score,nfev=info['nfev']))
            if score<mse:best,mse=x,score
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            trials.append(dict(glass_start=list(g),error=str(exc)))
        if mse<mse_stop:break
    return best,mse,dict(trials=trials,accuracy_certified=False)
