"""Numerical continuation in temporal polynomial coefficients for slow scans."""

from itertools import combinations, permutations
from numpy.polynomial import chebyshev as cheb
import numpy as np
from scipy.optimize import least_squares, lsq_linear

from boundary_fit import (HIGH, LOW, OFFSETS, TIMES, chart, forward_batch, starting_point,
                          threadpool_limits, nullcontext)
from geometry_fiber_slow import propose_after_grid, smooth_walls


def derivative_modes(data,times):
    """Real annihilating recurrences for derivatives of three complex tones."""
    z = data[:,0]+1j*data[:,1]
    span = np.ptp(times)
    u = 2*(times-(times[-1]+times[0])/2)/span
    coeff = cheb.chebfit(u,z,14)
    timespan = np.pi*span
    seen = []
    for center in (0., -.38, .38):
        moment = np.array([cheb.chebval(center,cheb.chebder(coeff,m=k))/(1j**k)
                           for k in range(9)])
        for first in (1,2):
            a = np.array([moment[k:k+3] for k in range(first,first+3)])
            b = moment[first+3:first+6]
            c = np.linalg.lstsq(np.r_[a.real,a.imag],-np.r_[b.real,b.imag],rcond=1e-10)[0]
            roots = np.roots(np.r_[1,c[::-1]])
            if max(abs(roots.imag)) > .3 or min(abs(roots.real)) < .003:
                continue
            f = np.sort(roots.real/timespan)
            if max(abs(f)) > 3.5 or any(max(abs(f-g)) < .0025 for g in seen):
                continue
            seen.append(f)
            basis = np.exp(2j*np.pi*times[:,None]*np.r_[0.,f])
            weights = np.linalg.lstsq(basis,z,rcond=1e-10)[0]
            yield weights[0], f, weights[1:]


def grid_modes(data,times):
    """Three-signed-frequency variable projection across the subrevolution band."""
    dt = np.ptp(times)
    grid = np.r_[np.arange(-34,0), np.arange(1,35)]/(32*dt)
    ids = np.unique(np.round(np.linspace(0,len(times)-1,29)).astype(int))
    t = times[ids]
    z = data[ids,0]+1j*data[ids,1]
    basis = np.exp(2j*np.pi*t[:,None]*grid)
    avg = basis.mean(axis=0)
    b = basis-avg
    goal = z-z.mean()
    gram, correlate = b.conj().T@b, b.conj().T@goal
    regularizer = 1e-13*np.eye(3)
    triples = np.array(list(combinations(range(len(grid)),3)))
    ranked = []
    for start in range(0,len(triples),2048):
        selection = triples[start:start+2048]
        g = gram[selection[:,:,None],selection[:,None,:]]
        coeff = np.linalg.solve(g+regularizer,correlate[selection][...,None])[...,0]
        r = np.einsum("tki,ki->kt",b[:,selection],coeff)-goal
        # The initial-phase prior roughly aligns each signed amplitude with
        # the real axis. Rank by forward mismatch and excess transverse tilt.
        excess = np.maximum(abs(coeff.imag)-.4*abs(coeff.real),0.).max(axis=1)
        norm = np.max(abs(r),axis=1)
        score = norm + 2e-5*excess + 1e-6*np.max(np.maximum(abs(coeff)-60,0.),axis=1)
        for i in np.argsort(score)[:80]:
            a = coeff[i]
            ranked.append((score[i],grid[selection[i]],z.mean()-avg[selection[i]]@a,a))
    used = []
    for score,f,dc,a in sorted(ranked,key=lambda item:item[0]):
        if any(max(abs(f-g))<.095/dt for g in used):
            continue
        used.append(f)
        yield dc,f,a
        if len(used)>=6:
            return


def temporal_fit(start, times, clean, degree, weight, iterations):
    u = 2*(times-(times[-1]+times[0])/2)/np.ptp(times)
    design = cheb.chebvander(u,degree)
    projector = np.linalg.pinv(design)
    magnitudes = np.linalg.norm(projector@clean,axis=1)
    # Exponent growth of analytic Taylor coefficients creates a severe
    # mismatch of units. Weight temporal modes as a numerical continuation.
    scales = np.maximum(magnitudes,1e-7)**weight
    matrix = projector/scales[:,None]
    def residual(x):
        values = forward_batch(x[None,:],times=times).reshape(len(times),2)
        return (matrix@(values-clean)).ravel()
    def derivative(x):
        values = forward_batch(x+OFFSETS,times=times).imag.reshape(len(times),36)/1e-22
        return (matrix@values).reshape(-1,18)
    return least_squares(residual,start,jac=derivative,bounds=(LOW,HIGH),x_scale="jac",
                         max_nfev=iterations, ftol=2e-14,xtol=2e-14,gtol=1e-13).x


def curved_newton(x,times,clean,iterations=160,strong=12):
    """Restore strong temporal moments after a weak-coordinate Newton step."""
    u = 2*(times-(times[-1]+times[0])/2)/np.ptp(times)
    projection = np.linalg.pinv(cheb.chebvander(u,11))
    width = HIGH-LOW
    def coeffs(p):
        ray = forward_batch(p[None,:],times=times).reshape(len(times),2)
        return (projection@(ray-clean)).ravel()
    def derivatives(p):
        ray = forward_batch(p+OFFSETS,times=times).imag.reshape(len(times),36)/1e-22
        return (projection@ray).reshape(-1,18)*width
    def bounds(p,limit):
        # Treat exactly active native faces as admissible one-sided steps.
        return np.maximum((LOW-p)/width,-limit), np.minimum((HIGH-p)/width,limit)
    def step(j,r,lo,hi):
        size = max(max(abs(r)),1e-14)
        return size * lsq_linear(j,-r/size,bounds=(lo/size,hi/size),
                                 method="bvls",tol=1e-13,max_iter=150).x
    trust = .015
    for _ in range(iterations):
        r = coeffs(x)
        j = derivatives(x)
        # Enforce first twelve coefficient rows on a predictor-corrector
        # trajectory. The predictor can then move along the weak fiber.
        weights = 1/np.maximum(np.linalg.norm(j,axis=1),1e-7)**.38
        base = np.linalg.norm(weights*r)
        lo,hi = bounds(x,trust)
        delta = step(weights[:,None]*j,weights*r,lo,hi)
        trial = np.clip(x+width*delta,LOW,HIGH)
        goal = (r+j@delta)[:strong]
        for correction in range(5):
            error = coeffs(trial)[:strong]-goal
            if max(abs(error)) < 3e-13:
                break
            jc = derivatives(trial)[:strong]
            lo,hi = bounds(trial,min(.05,trust))
            change = step(jc,error,lo,hi)
            candidate = np.clip(trial+width*change,LOW,HIGH)
            if max(abs(coeffs(candidate)[:strong]-goal)) >= max(abs(error)):
                break
            trial = candidate
        if np.linalg.norm(weights*coeffs(trial)) < base:
            x = trial
            trust = min(.15,trust*1.55)
        else:
            trust /= 3
        if trust < 2e-9:
            break
    return x


def propose(pairs, epsilon, *, times=TIMES, progress=None):
    times = np.asarray(times,float)
    data = np.asarray(pairs,float)
    sort = np.argsort(times)
    times, data = times[sort], data[sort]
    eps = float(epsilon)
    if np.ptp(times)<=0 or eps<=0:
        return None
    with (threadpool_limits(1) if threadpool_limits else nullcontext()):
        clean = smooth_walls(data,times,eps)
        if clean is None:
            return None
        # Including both span endpoints makes each restricted projection a
        # projection on the same normalized clock.
        ids = np.unique(np.round(np.linspace(0,len(times)-1,37)).astype(int))
        modes = list(grid_modes(clean,times)) + list(derivative_modes(clean,times))[:3]
        def loss(x, obs):
            return float(np.max(abs(forward_batch(x[None,:],times=times).reshape(-1,2)-obs)))
        def test(x):
            if loss(x,data) > eps:
                return None
            _,physical = forward_batch(x[None,:],times=times,check_physical=True)
            return chart(x) if physical[0] else None
        ranked = []
        for dc,f,a in modes:
            for order in permutations(range(3)):
                x = starting_point(dc,f,a,order)
                try:
                    x = temporal_fit(x,times[ids],clean[ids],8,.65,55)
                    ranked.append((loss(x,clean),x))
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
        full = []
        for _,x in sorted(ranked,key=lambda t:t[0])[:9]:
            x = temporal_fit(x,times[ids],clean[ids],11,.45,240)
            full.append((loss(x,clean),x))
            if result:=test(x):
                return result
        for _,x in sorted(full,key=lambda t:t[0])[:6]:
            x = curved_newton(x,times[ids],clean[ids])
            if progress:
                progress("curved",loss(x,clean))
            if result:=test(x):
                return result
        return propose_after_grid(data,eps,times=times,center=clean)
