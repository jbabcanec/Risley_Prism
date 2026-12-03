"""Weak-prism refinement in deflection-gain coordinates.

Use u=(n-1)*tan(ax) in place of ax for weak prisms. This is an exact, invertible
change of optimization variables, although its motivation is paraxial optics.
The forward model remains unchanged and the chain-rule Jacobian is exact for
the chosen transformation. Canonical full-record residuals accept candidates.
"""
import numpy as np
from scipy.optimize import least_squares
from .model import DT,LO,HI,RG,vec2pat
from .separable import ProjectedResidual,NONLINEAR
from .solve import trf


class GainResidual:
    def __init__(self,x0,y,mask):
        self.base=ProjectedResidual(x0,y.ravel(),np.repeat(mask,2),len(y),len(y)*DT)
        self.weak=np.flatnonzero(abs(x0[3:6])<2.)
        self.lo=LO[NONLINEAR].copy();self.hi=HI[NONLINEAR].copy()
        self.scale=RG[NONLINEAR].copy();self.q0=x0[NONLINEAR].copy()
        for j in self.weak:
            cap=(LO[9+j]-1)*np.tan(np.deg2rad(HI[3+j]))
            self.lo[3+j],self.hi[3+j]=-cap,cap;self.scale[3+j]=2*cap
            self.q0[3+j]=(x0[9+j]-1)*np.tan(np.deg2rad(x0[3+j]))

    def expand(self,q):
        physical=q.copy();D=np.eye(len(q))
        for j in self.weak:
            u=q[3+j];ng=q[9+j];tau=u/(ng-1)
            physical[3+j]=np.rad2deg(np.arctan(tau))
            factor=180/np.pi/(1+tau*tau)
            D[3+j,3+j]=factor/(ng-1)
            D[3+j,9+j]=-factor*u/(ng-1)**2
        return physical,D

    def fun(self,q):return self.base.fun(self.expand(q)[0])

    def jac(self,q):
        physical,D=self.expand(q)
        return self.base.jac(physical)@D


def polish_gains(x0,pattern,*,max_nfev=1000,prefix_points=200):
    """Refine a near fit while avoiding the curved glass/wedge product valley."""
    x0=np.asarray(x0,float);y=np.asarray(pattern,float)
    if x0.shape!=(18,) or not np.isfinite(x0).all() or np.any(x0<LO) or np.any(x0>HI):raise ValueError('Invalid estimate')
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<200 or not np.isfinite(y).all():raise ValueError('Invalid observations')
    for name,value in [('max_nfev',max_nfev),('prefix_points',prefix_points)]:
        if not isinstance(value,(int,np.integer)) or value<1:raise ValueError(f'Invalid {name}')
    p=min(prefix_points,len(y));r=GainResidual(x0,y[:p],np.ones(p,bool))
    baseline=float(np.mean((vec2pat(x0,len(y),len(y)*DT)-y)**2))
    fit=least_squares(r.fun,r.q0,jac=r.jac,bounds=(r.lo,r.hi),x_scale=r.scale,
        ftol=1e-14,xtol=1e-14,gtol=None,max_nfev=max_nfev)
    r.fun(fit.x);candidate=r.base.v.copy()
    candidate,mse=trf(candidate,y.ravel(),np.ones(2*len(y),bool),LO,HI,max_nfev=80,
        n_pts=len(y),time_limit=len(y)*DT)
    accepted=mse<baseline
    return (candidate if accepted else x0.copy()),min(mse,baseline),dict(
        accepted=bool(accepted),nfev=fit.nfev,weak_prisms=r.weak.tolist(),
        baseline_mse=baseline,proposal_mse=mse,accuracy_certified=False)
