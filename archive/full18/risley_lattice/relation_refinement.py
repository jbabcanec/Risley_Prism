"""Long local refinement under an observed near-repeated speed hypothesis."""
import numpy as np
from scipy.optimize import least_squares
from .model import DT, LO, HI, vec2pat
from .relations import RelationResidual
from .precision import polish_extended
from .fmodel import forward_point
from .ivx import MarginError


def polish_near_relation(x0, pattern, *, max_nfev=3000, mse_stop=1e-23):
    """Temporarily tie nearby signed speeds, then release the constraint.

    Candidate selection uses only full-record residuals and physical checks.
    This is a search heuristic, not a claim that near-equal speeds are equal.
    """
    x0=np.asarray(x0,float);y=np.asarray(pattern,float)
    if x0.shape!=(18,) or not np.isfinite(x0).all() or np.any(x0<LO) or np.any(x0>HI):
        raise ValueError('Invalid initial estimate')
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():
        raise ValueError('Expected at least 200 finite ordered samples')
    if not isinstance(max_nfev,(int,np.integer)) or max_nfev<1:raise ValueError('Invalid budget')
    if np.ndim(mse_stop)!=0 or not np.isfinite(mse_stop) or mse_stop<0:raise ValueError('Invalid threshold')
    n=len(y);T=n*DT
    score=float(np.mean((vec2pat(x0,n,T)-y)**2));best=x0.copy();trials=[]
    pairs=sorted(((i,j) for i in range(3) for j in range(i+1,3)),
        key=lambda pair:abs(abs(x0[pair[0]])-abs(x0[pair[1]])))
    for i,j in pairs:
        if abs(abs(x0[i])-abs(x0[j]))>=1/T or x0[i]*x0[j]==0:continue
        k=next(k for k in range(3) if k not in (i,j))
        B=np.zeros((3,2));B[k,0]=1;B[i,1]=1;B[j,1]=np.sign(x0[j]*x0[i])
        rec=dict(pair=[i,j],speed_map=B.tolist())
        try:
            r=RelationResidual(x0,y[:200],B)
            fit=least_squares(r.fun,r.q0,jac=r.jac,bounds=(r.lo,r.hi),x_scale=r.scale,
                max_nfev=max_nfev,ftol=1e-14,xtol=1e-14,gtol=None)
            r.fun(fit.x)
            candidate,_,info=polish_extended(r.base.v.copy(),y,max_nfev=1000)
            mse=float(np.mean((vec2pat(candidate,n,T)-y)**2))
            _,_,margins=forward_point(candidate,n,T)
            rec.update(mse=mse,nfev=fit.nfev,physical_margins=margins,release=info)
            if mse<score:best,score=candidate,mse
        except (ValueError,FloatingPointError,np.linalg.LinAlgError,MarginError) as exc:
            rec['error']=str(exc)
        trials.append(rec)
        if score<mse_stop:break
    return best,score,dict(trials=trials,accuracy_certified=False)
