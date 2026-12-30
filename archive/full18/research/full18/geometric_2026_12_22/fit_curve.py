"""Proposal search for a time-free ordered planar trace.

The two principal rates are integer multiples of a common angular scale.
All exposure coordinates along that scale are variable, constrained to
increase strictly. A third, initially flat wedge can supply another integer
harmonic. This module never certifies feasibility or impossibility.
"""
from math import floor, log2

import numpy as np
from scipy.optimize import linprog

from research.full18.realizability_2026_12_22.engine import fit as optics


def _seed(y,ratio):
    # These virtual positions serve only to initialize two complex tones.
    # They are replaced by the inferred monotone progress of the ray.
    t = np.arange(len(y))/20
    z = y[:,0]+1j*y[:,1]
    f,_,_,_ = optics._lines(t,z,2,float("inf"))
    if len(f)!=2 or not np.isfinite(f).all() or min(abs(f))<1e-10:
        raise ValueError("could not initialize two nonzero angular tones")
    f = f[np.argsort(abs(f))]
    if ratio is None:
        ratio = round(f[1]/f[0])
    if isinstance(ratio,bool) or not np.isfinite(ratio) or int(ratio)!=ratio or abs(ratio)<2:
        raise ValueError("expected a signed integer fast/slow ratio of magnitude at least two")
    f[0] = f[1]/ratio
    f[1] = f[0]*ratio
    basis = np.exp(2j*np.pi*t[:,None]*np.r_[0,f])
    coeff = np.linalg.lstsq(basis,z,rcond=None)[0]
    b,a = coeff[0],coeff[1:]
    g = 4.
    d = np.clip(max(46.,max(abs(a))/.12),46.,200.)
    n = 1.5
    r = np.clip(abs(a)/((d+(g+3/n)*np.array([2,1]))*(n-1)),0.,.30)
    offsets = np.clip([b.real,b.imag],-5.,5.)
    x = np.r_[f,0.,r,0.,np.angle(a)/(2*np.pi),0.,[n]*3,d,g,0.,0.,offsets]
    return x,t


def _nearest(x,t,y,steps=5):
    # Point-to-curve Gauss-Newton steps. Back off before any knot crosses
    # its neighbor. A corner in the target never changes row order.
    for _ in range(steps):
        q,valid,J,*_ = optics._rays(x,t,True)
        if not valid.all():
            break
        tangent = J[:,:,6:9]@x[:3]
        dt = -np.sum(tangent*(q-y),axis=1)/np.maximum(np.sum(tangent**2,axis=1),1e-18)
        gap_loss = -np.diff(dt)
        mask = gap_loss>0
        alpha = 1.
        if mask.any():
            alpha = min(1.,.95*np.min(np.diff(t)[mask]/gap_loss[mask]))
        tt = t + alpha*dt
        if not (np.isfinite(tt).all() and (np.diff(tt)>0).all()):
            break
        t = tt
    return t


def _normal(x,t,y,ids):
    q,valid,J,*_ = optics._rays(x,t,True)
    if not valid.all():
        raise ValueError("invalid trial ray")
    v = J[:,:,6:9]@x[:3]
    perp = v[:,::-1]*np.array([1.,-1.])
    norm = np.linalg.norm(perp,axis=1)[:,None]
    perp /= np.maximum(norm,1e-15)
    r = np.sum(perp*(q-y),axis=1)
    B = np.sum(perp[:,:,None]*J[:,:,ids],axis=1)
    return q,J,perp,r,B


def _step(B,r,sizes):
    n = len(sizes)
    h = np.column_stack([np.vstack([B,-B]),-np.ones(2*len(r))])
    return linprog([0.]*n+[1.],A_ub=h,b_ub=np.r_[-r,r],
                   bounds=[(-v,v) for v in sizes]+[(0,None)],method="highs")


_CORE = [3,4,6,16,17]


def _refine(x,t,y,third=False,steps=10):
    t = _nearest(x,t,y,10)
    ids = _CORE+([5,8] if third else [])
    sizes = [.003,.003,.01,.05,.05]+([.003,.08] if third else [])
    for _ in range(steps):
        q,_,_,r,B = _normal(x,t,y,ids)
        lp = _step(B,r,sizes)
        if not lp.success:
            break
        baseline = np.max(np.linalg.norm(q-y,axis=1))
        for alpha in (1.,.5,.25,.125,.0625):
            xx = x.copy()
            xx[ids] += alpha*lp.x[:-1]
            for j in range(3):
                if xx[j+3]<0:
                    xx[j+3] *= -1
                    xx[j+6] += .5
            if np.max(xx[3:6])>.3249 or np.max(abs(xx[16:18]))>5:
                continue
            tt = _nearest(xx,t,y)
            error = np.linalg.norm(optics.forward(xx,tt)-y,axis=1).max()
            if np.min(np.diff(tt))>0 and error < baseline-1e-9:
                x,t = xx,tt
                break
        else:
            break
    return x,t


def _harmonics(x,t,y):
    # At r3=0 the two Cartesian slope columns are obtained by changing
    # the unused phase by a quarter turn. Rotate these at each trial rate.
    _,J,perp,r,B = _normal(x,t,y,_CORE)
    quarter = x.copy()
    quarter[8] = .25
    by = optics._rays(quarter,t,True)[2][:,:,5]
    D = np.sum(perp*J[:,:,5],axis=1)-1j*np.sum(perp*by,axis=1)
    rows = np.argsort(-abs(r))[:80]
    ratio = round(x[1]/x[0])
    limit = min(96,3*abs(ratio))
    seeds = []
    for k in range(-limit,limit+1):
        if k in (0,1,ratio):
            continue
        T = D*np.exp(2j*np.pi*t*x[0]*k)
        H = np.column_stack([B,T.real,-T.imag])[rows]
        lp = _step(H,r[rows],[.002,.002,.01,.05,.05,.002,.002])
        if not lp.success:
            continue
        xx = x.copy()
        xx[_CORE] += lp.x[:5]
        xx[2] = x[0]*k
        xx[5] = np.hypot(*lp.x[5:7])
        xx[8] = np.arctan2(lp.x[6],lp.x[5])/(2*np.pi)
        if np.min(xx[3:6])>=0 and np.max(xx[3:6])<=.3249 and np.max(abs(xx[16:18]))<=5:
            seeds.append((lp.fun,xx))
    return [s for _,s in sorted(seeds,key=lambda v:v[0])[:6]]


def sampled_error(x,t,y,steps=16,*,axes=False):
    """Diagnostic Euclidean or per-axis maximum in mm. No proof by sampling."""
    t = np.asarray(t,float)
    y = np.asarray(y,float)
    if not isinstance(steps,int) or steps<1:
        raise ValueError("expected a positive sample count")
    ts = np.concatenate([t[:-1]+u*np.diff(t) for u in np.arange(steps)/steps]+[t[-1:]])
    ys = np.concatenate([y[:-1]+u*np.diff(y,axis=0) for u in np.arange(steps)/steps]+[y[-1:]])
    delta = optics.forward(x,ts)-ys
    err = np.abs(delta) if axes else np.linalg.norm(delta,axis=1)
    return float(err.max()) if np.isfinite(err).all() else float("inf")


def _export(x,t):
    x = x.copy()
    x[6:9] = (x[6:9]+t[0]*x[:3]+.5)%1-.5
    multiples = np.rint(x[:3]/x[0])
    # Dyadic rates keep integer ratios exact under decimal serialization.
    unit = np.copysign(2.**floor(log2(3.5/max(abs(multiples)))),x[0])
    t = (t-t[0])*(x[0]/unit)
    x[:3] = multiples*unit
    if not (np.diff(t)>0).all() or not np.isfinite(t).all():
        raise ValueError("could not find a strictly ordered phase")
    return x,t


def fit(points,ratio=None,*,third=True):
    """Return a proposed native 18-vector and increasing exposure seconds.

    Inputs are ordered x,y pairs in mm. ratio is an optional signed integer
    fast/slow multiplier. None estimates the ratio from the input. If third
    is false one wedge remains flat. No deadline, timing data, instrument
    settings or source record identity enter. A caller must separately check
    the continuous curve, signs and hardware bounds. Failure is inconclusive.
    """
    y = np.asarray(points,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<4 or not np.isfinite(y).all():
        raise ValueError("need at least four finite ordered planar points")
    x,t = _seed(y,ratio)
    x,t = _refine(x,t,y)
    best = sampled_error(x,t,y),x,t
    if third:
        for xx in _harmonics(x,t,y):
            try:
                xx,tt = _refine(xx,t,y,third=True)
            except ValueError:
                continue
            score = sampled_error(xx,tt,y)
            if score<best[0]:
                best = score,xx,tt
    if not np.isfinite(best[0]):
        raise ValueError("no finite continuous-path proposal")
    return _export(*best[1:])


def _nearest_axes(x,t,y):
    # In the linearized path, a supporting face of the smallest axis-aligned
    # square occurs at a corner with residuals of equal absolute value.
    t = _nearest(x,t,y,4)
    for _ in range(4):
        q,valid,J,*_ = optics._rays(x,t,True)
        if not valid.all():
            break
        v = J[:,:,6:9]@x[:3]
        dt = -np.sum(np.sign(v)*(q-y),axis=1)/np.maximum(np.sum(abs(v),axis=1),1e-15)
        trial = t+dt
        if not np.isfinite(trial).all() or np.any(np.diff(trial)<=0):
            break
        t = trial
    return t


def fit_axes(points,ratio=None,*,relax_ratio=False):
    """Two active prisms, minimizing the maximum absolute coordinate error.

    Supply an integer signed fast/slow ratio or infer one from the sample
    order. With relax_ratio=True permit small changes to the slower motor's
    rate during optimization. Every proposal still needs interval replay.
    """
    y = np.asarray(points,float)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<4 or not np.isfinite(y).all():
        raise ValueError("need at least four finite ordered planar points")
    x,t = _seed(y,ratio)
    t = _nearest_axes(x,t,y)
    ids = _CORE+([0] if relax_ratio else [])
    sizes = [.003,.003,.01,.05,.05]+([.001] if relax_ratio else [])
    for _ in range(10):
        q,_,perp,r,B = _normal(x,t,y,ids)
        # The dual norm of the maximum coordinate norm is the 1-norm.
        scale = np.maximum(np.sum(abs(perp),axis=1),1e-15)
        lp = _step(B/scale[:,None],r/scale,sizes)
        if not lp.success:
            break
        baseline = np.max(abs(q-y))
        for alpha in (1.,.5,.25,.125,.0625):
            xx = x.copy()
            xx[ids] += alpha*lp.x[:-1]
            if (np.min(xx[3:5])<0 or np.max(xx[3:5])>.3249 or
                    np.max(abs(xx[16:18]))>5 or xx[0]*x[0]<=0):
                continue
            tt = _nearest_axes(xx,t,y)
            error = np.max(abs(optics.forward(xx,tt)-y))
            if error < baseline-1e-9:
                x,t = xx,tt
                break
        else:
            break
    if not np.isfinite(sampled_error(x,t,y)):
        raise ValueError("no finite path proposal")
    if relax_ratio:
        x[6:9] = (x[6:9]+t[0]*x[:3]+.5)%1-.5
        factor = 2.**floor(log2(3.5/max(abs(x[:3]))))
        x[:3] *= factor
        return x,(t-t[0])/factor
    return _export(x,t)
