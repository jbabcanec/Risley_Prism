"""Observations-only short-arc proposals using smooth corrections inside every data band."""

from contextlib import nullcontext
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"practical_2026_11_18"))
from boundary_fit import forward_batch, minimax, spectral_modes, starting_point, threadpool_limits, chart
from boundary_fit_slow import curved_newton,grid_modes,derivative_modes,temporal_fit
from geometry_fiber_slow import MomentProfile, slow_seeds, propose_after_grid
from timed_trace import timed_result


def strip_center(times,data,epsilon):
    """Select the lowest Chebyshev degree whose uniform errors respect both coordinate bands."""
    u=2*(times-times[0])/np.ptp(times)-1
    design=np.polynomial.chebyshev.chebvander(u,28)
    def fit(axis, degree):
        basis=design[:,:degree+1]
        ls=np.linalg.lstsq(basis,data[:,axis],rcond=1e-12)[0]
        prediction=basis@ls
        residual=(data[:,axis]-prediction)/epsilon
        rows=np.c_[np.r_[basis,-basis],-np.ones(2*len(data))]
        result=linprog(np.r_[np.zeros(degree+1),1],A_ub=rows,
                       b_ub=np.r_[residual,-residual],
                       bounds=[(None,None)]*(degree+1)+[(0,None)],method="highs")
        if result.success:
            return prediction+epsilon*(basis@result.x[:-1]),result.x[-1]
        return None,np.inf
    smooth=[]
    degrees=[]
    for axis in (0,1):
        for degree in range(4,27,2):
            estimate,width=fit(axis,degree)
            if width<=1.00025:
                # Two further terms avoid bias at either edge of a degree cutoff.
                estimate,width=fit(axis,degree+2)
                smooth.append(estimate)
                degrees.append(degree+2)
                break
        else:
            return None
    return np.column_stack(smooth),max(degrees)


def band_target(times,ray,data,eps,degree):
    """Move the ray into all observation bands with a small smooth correction.

    The LP penalizes high-order temporal coefficients most. This allows the
    resulting target to retain unmeasured detail from the current physical ray.
    """
    u=2*(times-times[0])/np.ptp(times)-1
    basis=np.polynomial.chebyshev.chebvander(u,degree)
    m=basis.shape[1]
    matrix=np.r_[np.c_[basis,np.zeros_like(basis)],np.c_[-basis,np.zeros_like(basis)],
                 np.c_[np.eye(m),-np.eye(m)],np.c_[-np.eye(m),-np.eye(m)]]
    moved=ray.copy()
    for axis in (0,1):
        r=(data[:,axis]-ray[:,axis])/eps
        for width in (.998,1.0):
            rhs=np.r_[r+width,width-r,np.zeros(2*m)]
            lp=linprog(np.r_[np.zeros(m),1.3**np.arange(m)],A_ub=matrix,b_ub=rhs,
                       bounds=[(None,None)]*m+[(0,None)]*m,method="highs")
            if lp.success:
                moved[:,axis]+=eps*(basis@lp.x[:m])
                break
        else:
            return None
    return moved


def refine_active_rows(times,data,eps,smooth):
    """Sharpen a smooth proposal when only a subset shares an extreme displacement."""
    u=2*(times-times[0])/np.ptp(times)-1
    design=np.polynomial.chebyshev.chebvander(u,28)
    refined=smooth.copy()
    changed=False
    for axis in (0,1):
        residual=(data[:,axis]-smooth[:,axis])/eps
        active=np.flatnonzero(abs(residual)>.982)
        if len(active)<22:
            continue
        signs=np.sign(residual[active])
        chosen=None
        for degree in range(6,min(26,(len(active)-6)//2)+1,2):
            basis=design[:,:degree+1]
            base=basis@np.linalg.lstsq(basis,smooth[:,axis],rcond=1e-13)[0]
            rhs=(data[active,axis]-base[active])/eps-signs
            present=np.c_[basis[active],signs]
            change=np.linalg.lstsq(present,rhs,rcond=1e-11)[0]
            distance=np.max(abs(present@change-rhs))
            candidate=base+eps*(basis@change[:-1])
            if (abs(change[-1])<.025 and distance<.001
                and np.max(abs(candidate-data[:,axis]))<=1.0005*eps):
                if chosen is None or distance<.8*chosen[0]:
                    chosen=(distance,candidate)
        if chosen:
            refined[:,axis]=chosen[1]
            changed=True
    return refined if changed else smooth


def _search(times,data,eps,accept,progress):
    strips=strip_center(times,data,eps)
    if strips is None:
        return None
    smooth,degree=strips
    smooth=refine_active_rows(times,data,eps,smooth)
    if progress:
        progress("degree",degree)
    def ray(p):
        return forward_batch(p[None,:],times=times)[:,0].reshape(-1,2)
    def original_error(p):
        return float(np.max(abs(ray(p)-data)))
    candidates=slow_seeds(smooth,times)
    for dc,f,a in spectral_modes(smooth,times):
        candidates.extend(starting_point(dc,f,a,order) for order in permutations(range(3)))
    ids=np.unique(np.round(np.linspace(0,len(times)-1,37)).astype(int))
    grid=list(grid_modes(smooth,times))+list(derivative_modes(smooth,times))[:3]
    grid_candidates=[]
    for dc,f,a in grid:
        for order in permutations(range(3)):
            x=starting_point(dc,f,a,order)
            try:
                x=temporal_fit(x,times[ids],smooth[ids],8,.65,55)
                grid_candidates.append((float(np.max(abs(ray(x)-smooth))),x))
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):
                continue
    deep=[]
    for _,x in sorted(grid_candidates,key=lambda pair:pair[0])[:9]:
        x=temporal_fit(x,times[ids],smooth[ids],11,.45,240)
        deep.append((float(np.max(abs(ray(x)-smooth))),x))
        if original_error(x)<=eps and (found:=accept(x)):
            return found
    for _,x in sorted(deep,key=lambda pair:pair[0])[:6]:
        x=curved_newton(x,times[ids],smooth[ids],iterations=160)
        x=minimax(x,data.ravel(),target=eps*(1-1e-10),steps=48,times=times)
        loss=original_error(x)
        if progress:
            progress("grid",loss/eps)
        if loss<=eps and (found:=accept(x)):
            return found
        candidates.append(x)
    for gain,budget,limit in ((1.3,80,7),(1.6,180,4),(1.9,320,3)):
        profile=MomentProfile(smooth,times,gain)
        best=[]
        for seed in candidates:
            try:
                x=profile.fit(seed,budget)
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):
                continue
            loss=original_error(x)
            best.append((loss,x))
            if loss<=eps and (found:=accept(x)):
                return found
        best.sort(key=lambda s:s[0])
        if not best:
            return None
        if progress:
            progress("profile",best[0][0]/eps)
        candidates=[item[1] for item in best[:limit]]
        if best[0][0]<10*eps:
            for pos,x in enumerate(candidates[:3]):
                x=minimax(x,data.ravel(),target=eps*(1-1e-10),steps=42,times=times)
                loss=original_error(x)
                if progress:
                    progress("minimax",loss/eps)
                if loss<=eps and (found:=accept(x)):
                    return found
                if loss<4*eps:
                    for _ in range(3):
                        target=band_target(times,ray(x),data,eps,degree+1)
                        if target is None:
                            break
                        trial=curved_newton(x,times[ids],target[ids],iterations=100)
                        trial=minimax(trial,data.ravel(),target=eps*(1-1e-10),steps=45,times=times)
                        new=original_error(trial)
                        if new<=eps and (found:=accept(trial)):
                            return found
                        if new>=loss:
                            break
                        x,loss=trial,new
                candidates[pos]=x
    candidate=propose_after_grid(data,eps,times=times,center=smooth)
    return accept(candidate) if candidate else None


def propose(pairs,epsilon,*,times,progress=None):
    """Return a certified native chart or None, with no negative inference."""
    times=tuple(map(Q,times))
    pairs=tuple(tuple(map(Q,row)) for row in pairs)
    eps=Q(epsilon)
    if len(times)!=200 or len(pairs)!=200 or len(set(times))<32 or eps<=0:
        return None
    order=np.argsort(np.asarray(times,float))
    t=np.asarray(times,float)[order]
    data=np.asarray(pairs,float)[order]
    if data.shape!=(200,2) or not (np.all(np.isfinite(t)) and np.all(np.isfinite(data))):
        return None
    def accept(p):
        candidate=p if isinstance(p,dict) else chart(p)
        verdict=timed_result(times,pairs,eps,candidate)
        return candidate if verdict and verdict["status"]=="YES" else None
    with (threadpool_limits(1) if threadpool_limits else nullcontext()):
        return _search(t,data,float(eps),accept,progress)
