"""Local residual polishing using scaled parameter corrections.

This is a numerical candidate finder, not a convergence/accuracy certificate.
The complex-step Jacobian proposes a Gauss--Newton step, and line search checks
the exact canonical forward residual. No absolute gradient cutoff is used.
"""
import numpy as np

from .model import DT, LO, HI, RG, vec2pat
from .separable import affine_geometry, LINEAR


def smooth_jacobian(x, n_points, time_limit):
    """Complex-step Jacobian of the smooth ratio form; canonical acceptance."""
    h=1e-25
    batch=np.broadcast_to(x,(18,18)).astype(complex).copy()
    batch[np.arange(18),np.arange(18)]+=1j*h
    b,A=affine_geometry(batch,n_points,time_limit)
    F=b+np.einsum('kmi,ki->km',A,batch[:,LINEAR])
    return (F.imag/h).T


def polish_precision(x0, pattern, *, max_steps=80, mask=None):
    """Refine an existing candidate; return x, canonical MSE and step history."""
    y=np.asarray(pattern,float)
    x=np.asarray(x0,float).copy()
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<1 or not np.isfinite(y).all():
        raise ValueError('Expected finite ordered 2D observations')
    if x.shape!=(18,) or not np.isfinite(x).all() or np.any(x<LO) or np.any(x>HI):
        raise ValueError('Expected an initial point inside the parameter box')
    if not isinstance(max_steps,(int,np.integer)) or max_steps<1:
        raise ValueError('max_steps must be a positive integer')
    keep=np.ones(len(y),bool) if mask is None else np.asarray(mask,bool)
    if keep.shape!=(len(y),) or not keep.any():
        raise ValueError('Expected a nonempty sample mask')
    m=np.repeat(keep,2);n=len(y);T=n*DT
    def residual(v):return (vec2pat(v,n,T)-y).ravel()[m]
    f=residual(x);cost=float(f@f);history=[]
    for iteration in range(max_steps):
        J=smooth_jacobian(x,n,T)[m]*RG
        step=np.linalg.lstsq(J,-f,rcond=1e-15)[0]*RG
        if not np.isfinite(step).all():break
        # If a coordinate is at its box boundary and points outwards, solve on
        # the remaining columns. This is an active-set proposal, not a theorem.
        active=((x-LO<1e-12*RG)&(step<0))|((HI-x<1e-12*RG)&(step>0))
        if active.any():
            free=~active
            step=np.zeros(18)
            step[free]=np.linalg.lstsq(J[:,free],-f,rcond=1e-15)[0]*RG[free]
        room=np.full(18,np.inf)
        pos=step>0;neg=step<0
        room[pos]=(HI[pos]-x[pos])/step[pos]
        room[neg]=(LO[neg]-x[neg])/step[neg]
        cap=min(1.,max(0.,float(np.min(room))))
        alpha=cap if cap==1 else .999*cap
        accepted=False;next_cost=cost
        for _ in range(30):
            trial=np.clip(x+alpha*step,LO,HI)
            ft=residual(trial);next_cost=float(ft@ft)
            if next_cost<cost:
                x,f=trial,ft;accepted=True;break
            alpha*=.5
        history.append(dict(iteration=iteration,mse=cost/len(f),
            proposed_max_native_step=float(np.max(abs(step))),
            alpha=alpha,accepted=accepted,active=int(active.sum())))
        if not accepted:break
        cost=next_cost
        if cost/len(f)<1e-26:break
    return x,cost/len(f),dict(iterations=history,accuracy_certified=False)


def polish_extended(x0, pattern, *, prefix_points=200, max_nfev=1000, mask=None):
    """Spend the nonlinear iteration budget on a prefix, verify the full trace.

    A small gradient/residual is not a parameter-error guarantee. This optional
    path uses a longer nonlinear budget without an absolute gradient cutoff.
    The original full-record estimate is retained if the new residual is worse.
    """
    from scipy.optimize import least_squares
    from .separable import ProjectedResidual, NONLINEAR
    from .solve import trf
    y=np.asarray(pattern,float);x=np.asarray(x0,float).copy()
    if y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(y).all() or len(y)<1:
        raise ValueError('Expected finite ordered 2D observations')
    if x.shape!=(18,) or not np.isfinite(x).all() or np.any(x<LO) or np.any(x>HI):
        raise ValueError('Expected an initial point inside the parameter box')
    for name,value in [('prefix_points',prefix_points),('max_nfev',max_nfev)]:
        if not isinstance(value,(int,np.integer)) or value<1:raise ValueError(f'Invalid {name}')
    keep=np.ones(len(y),bool) if mask is None else np.asarray(mask,bool)
    if keep.shape!=(len(y),) or not keep.any():raise ValueError('Expected a nonempty mask')
    p=min(prefix_points,len(y));mp=keep[:p]
    if not mp.any():raise ValueError('No retained prefix samples')
    baseline=float(np.mean((vec2pat(x,len(y),len(y)*DT)[keep]-y[keep])**2))
    r=ProjectedResidual(x,y[:p].ravel(),np.repeat(mp,2),p,p*DT)
    fit=least_squares(r.fun,x[NONLINEAR],jac=r.jac,
        bounds=(LO[NONLINEAR],HI[NONLINEAR]),x_scale=RG[NONLINEAR],
        ftol=1e-14,gtol=None,xtol=1e-14,max_nfev=max_nfev)
    r.fun(fit.x);candidate=r.v.copy()
    candidate,mse=trf(candidate,y.ravel(),np.repeat(keep,2),LO,HI,
        max_nfev=80,n_pts=len(y),time_limit=len(y)*DT)
    accepted=mse<baseline
    return (candidate if accepted else x),min(mse,baseline),dict(
        accepted=bool(accepted),nfev=fit.nfev,message=fit.message,
        prefix_points=p,baseline_mse=baseline,proposal_mse=mse,accuracy_certified=False)
