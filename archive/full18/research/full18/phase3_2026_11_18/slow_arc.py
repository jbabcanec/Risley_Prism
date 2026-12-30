"""Observation-driven optical moment search on a short, smooth workpiece arc."""

from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"practical_2026_11_18"))
from boundary_fit_slow import (HIGH, LOW, OFFSETS, TIMES, chart,
                               forward_batch,
                               starting_point, threadpool_limits)
from slow_fiber import batch_newton, optical_neighbors
from slow_modes import split_seeds
from slow_walls import decode


class Moments:
    """Small moment system on scaled time and scaled native coordinates."""
    def __init__(self,times,center):
        self.span = float(np.ptp(times))
        midpoint = (times[0]+times[-1])/2
        degree = 14
        u = 2*(times-midpoint)/self.span
        values = np.linalg.lstsq(np.polynomial.chebyshev.chebvander(u,degree+4),center,rcond=1e-12)[0]
        k = np.arange(26)
        alpha = (k+.5)*np.pi/len(k)
        self.times = midpoint+.5*self.span*np.cos(alpha)
        self.matrix = np.cos(np.outer(np.arange(degree+1),alpha))*2/len(k)
        self.matrix[0] /= 2
        self.center = np.polynomial.chebyshev.chebval(np.cos(alpha),values).T
        self.width = HIGH-LOW
        self.width[:3] = min(7.,1.5/self.span)


    def values(self,x):
        """Moment residuals for each row of a batch."""
        ray = forward_batch(x,times=self.times).reshape(len(self.times),2,-1)
        delta = ray-self.center[:,:,None]
        return np.einsum("ki,ian->nka",self.matrix,delta).reshape(len(x),-1)

    def derivative(self,x):
        ray = forward_batch((x[:,None,:]+OFFSETS).reshape(-1,18),times=self.times)
        deriv = (ray.imag/1e-22).reshape(len(self.times),2,len(x),18)
        return np.einsum("ki,ianj->nkaj",self.matrix,deriv).reshape(len(x),-1,18)*self.width


def propose(pairs,epsilon,*,times=TIMES,progress=None):
    """Propose a chart for a smooth 200-row arc; replay it on the original bands."""
    times = np.asarray(times,float)
    data = np.asarray(pairs,float)
    eps = float(epsilon)
    if (times.shape!=(200,) or data.shape!=(200,2) or eps<=0 or not np.isfinite(eps)
            or not np.all(np.isfinite(times)) or not np.all(np.isfinite(data))):
        return None
    order = np.argsort(times)
    times,data = times[order],data[order]
    with (threadpool_limits(1) if threadpool_limits else nullcontext()):
        decoded = decode(times,data,eps)
        if decoded is None:
            return None
        center,metadata = decoded
        if progress:
            progress("decoded",metadata)
        model = Moments(times,center)
        seeds = split_seeds(times,center,starting_point)
        if not len(seeds):
            return None
        elite = []

        def evaluate(pool):
            points = batch_newton(model,pool,LOW,HIGH,iterations=90)
            hits,valid = forward_batch(points,check_physical=True,times=times)
            score = np.max(abs(hits-center.ravel()[:,None]),axis=0)
            observed = np.max(abs(hits-data.ravel()[:,None]),axis=0)
            good = np.flatnonzero(valid & (observed<=eps))
            if progress:
                progress("pool",{"count":len(pool), "center_error":float(np.min(score)),
                                 "observed_error":float(np.min(observed))})
            if len(good):
                return chart(points[good[np.argmin(observed[good])]])
            candidates = elite + [(score[i],points[i]) for i in np.flatnonzero(valid)]
            candidates.sort(key=lambda item:item[0])
            elite.clear()
            for err,x in candidates:
                if all(np.linalg.norm((x-y)/model.width)>.08 for _,y in elite):
                    elite.append((err,x))
                    if len(elite)==5:
                        break
            return None

        # Cover successively distinct clock cells before perturbing optics.
        for pool in np.array_split(seeds,15)[:8]:
            if found:=evaluate(pool):
                return found
        for generation in range(4):
            if not elite:
                break
            pool = optical_neighbors(model,[x for _,x in elite],LOW,HIGH,36,58+generation)
            if found:=evaluate(pool):
                return found
    return None


