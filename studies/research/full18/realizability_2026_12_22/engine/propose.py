"""Numerical discovery on shared hardware. Every output needs proof.replay."""
from math import ceil
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import fit
from .cover import _program
from .proof import rational


def _wrap(x,prior):
    x = x.copy()
    if prior == "december":
        x[6:9] = (x[6:9]+.5)%1-.5
    return x


def _adjust(y,t,x,prior,limit,ordered,eps,stop):
    """Damped Gauss-Newton eliminating all m time corrections in linear work."""
    lo,hi = fit._limits(prior)
    # In scaled coordinates the derivative with respect to a reading time
    # is just the three derivatives with respect to turns times their Hz.
    scale = (hi-lo)*.1
    scale[6:9] = .05
    scale[:3] = .1/max(1.,t.max())
    damp = 1.e-3
    idx = np.arange(len(y))
    spacing = min(1e-11,limit/(2*len(y)))
    for _ in range(65):
        if perf_counter() >= stop:
            return
        f,ok,j,_,_ = fit._rays(x,t,True)
        if not np.all(ok):
            return
        r = f-y
        if np.max(abs(r)) <= eps:
            yield _wrap(x,prior),t
            return
        dt = j[:,:,6:9]@x[:3]
        j *= scale
        dot = np.einsum("mi,mij->mj",dt,j)
        speed = np.einsum("mi,mi->m",dt,dt)
        a = j.reshape(-1,18)
        b = r.reshape(-1)
        cost = b@b
        for trial in range(8):
            diag = speed + damp*max(1.,np.mean(speed))
            # Schur complement of the diagonal block for exposure times.
            normal = a.T@a - dot.T@(dot/diag[:,None])
            rhs = a.T@b - dot.T@(np.einsum("mi,mi->m",dt,r)/diag)
            dx = np.linalg.solve(normal+np.eye(18)*damp*max(1.,np.trace(normal)/18),-rhs)
            z = np.clip(x+dx*scale,lo,hi)
            change = np.einsum("mij,j->mi",j,(z-x)/scale)
            shift = -np.einsum("mi,mi->m",dt,r+change)/diag
            u = np.clip(t+shift,0.,limit)
            if ordered:
                u = np.maximum.accumulate(u-idx*spacing)+idx*spacing
                u = np.minimum(u,limit-spacing*(len(y)-1-idx))
            if np.sum((fit.forward(z,u)-y)**2) < cost:
                t,x,damp = u,_wrap(z,prior),max(1e-12,damp*.3)
                break
            damp *= 5
        else:
            return


def fitted(p,y,eps,stop):
    """Use the true fixed times or infer the clock together with the hardware."""
    slots = p.slots
    size = len(y)
    horizon = (float(p.deadline) if p.deadline is not None else max(1.,size/10))
    t = np.asarray(slots,float) if slots is not None else np.linspace(0,horizon,size)
    guesses = [t]
    if not p.ordered and size>1:
        centered = y-y.mean(axis=0)
        order = np.argsort(np.arctan2(centered[:,1],centered[:,0]))
        guesses.append(t[np.argsort(order)])
    if slots is None and size>2:
        distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(y,axis=0),axis=1))]
        if distance[-1] > 0:
            guesses.append(.2*t+.8*horizon*distance/distance[-1])
    for i,t in enumerate(guesses):
        if perf_counter() >= stop:
            return
        end = stop-(stop-perf_counter())*(1-1/(len(guesses)-i))
        latent = slots is None or not p.ordered
        for x in fit.proposals(y,eps,t,p.prior,end,near=latent):
            if perf_counter() >= stop:
                return
            if slots is not None and p.ordered:
                yield x,slots
                continue
            if slots is None:
                yield from _adjust(y,t,x,p.prior,horizon,p.ordered,eps,end)
                continue
            # Preserve the exact tick fractions even on a shuffled grid.
            order = np.argsort(t)
            inverse = np.argsort(order)
            yield x,tuple(slots[j] for j in inverse)
            if size <= 768:
                z = fit.forward(x,t[order])
                if not np.all(np.isfinite(z)):
                    continue
                cost = np.sum((y[:,None,:]-z[None,:,:])**2,axis=2)
                _,perm = linear_sum_assignment(cost)
                if not np.array_equal(perm,inverse):
                    assigned = tuple(slots[j] for j in perm)
                    yield x,assigned
                    yield from ((v,assigned) for v in fit.proposals(
                        y,eps,np.asarray(assigned,float),p.prior,
                        min(end,perf_counter()+.06)))


def independent(p,y,eps,stop):
    """Solve all three orientations per point, then wind one shared trajectory.

    This accelerator also handles radii outside the two-active-wedge disk.
    Neither the phase fit nor this particular duration is a lower bound.
    """
    if p.mode != "free" or eps <= 0:
        return
    n = len(y)
    radius = np.linalg.norm(y,axis=1)
    arg = np.arctan2(y[:,1],y[:,0])/(2*np.pi)
    zero = np.zeros(n)
    for index,r,gap in ((1.55,.324,8.), (1.52,.29,4.), (1.65,.31,6.), (1.8,.26,5.)):
        if p.prior=="december" and index>1.55:
            continue
        x = [0.]*3+[r]*3+[0.]*3+[index]*3+[200.,gap]+[0.]*4
        delta = np.arccos(np.clip((radius/(210*r*(index-1))-1)/2,-.5,.995))/(2*np.pi)
        angles = np.array([arg-delta,arg,arg+delta])
        for _ in range(30):
            if perf_counter() >= stop:
                return
            x[6:9] = angles
            f,ok,j,_,_ = fit._rays(x,zero,True)
            residual = f-y
            if np.all(ok) and np.max(abs(residual)) < .04*eps:
                x[6:9] = [0.]*3
                phases = [tuple(map(rational,row)) for row in (angles.T%1)]
                for factor in (150,500,2000,10000):
                    base = max(8,ceil(factor/eps))
                    scanner = list(map(rational,x))
                    times = _program(scanner,phases,base)
                    if p.deadline is not None and times[-1] > p.deadline:
                        return
                    yield scanner,times
                return
            a = j[:,:,6:9]
            normal = a@a.transpose(0,2,1)+np.eye(2)*.001
            step = np.linalg.solve(normal,residual[:,:,None])[:,:,0]
            angles -= np.clip(np.einsum("mij,mi->jm",a,step),-.04,.04)
