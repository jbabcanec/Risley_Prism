"""Correct a fitted scanner's integer turn counts using the coupled optical Jacobian.

This proposal uses a local linear inverse. All returned charts require the
ordinary independent stock, aperture and original-row replay.
"""
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np

STOCK = Path(__file__).resolve().parents[1] / "yes_guarantee_2026_11_18"
if str(STOCK) not in sys.path:
    sys.path.insert(0,str(STOCK))
import full_phase_proposals as model
from closed_band import centered_scanner
import geometry_witness
import stock


def clock_coordinates(clock):
    """Identify a candidate coarse cadence and the exact timing deviations from it."""
    clock = [stock.graph.exact(t) for t in clock]
    delta = sorted(b-a for a,b in zip(clock,clock[1:]))
    if not delta or delta[0] <= 0:
        return None
    seed = delta[len(delta)//2]
    ticks = [round((t-clock[0])/seed) for t in clock]
    if len(set(ticks)) != len(ticks):
        return None
    extent = ticks[-1]
    period = (clock[-1]-clock[0])/extent
    offsets = [t-clock[0]-n*period for t,n in zip(clock,ticks)]
    if max(map(abs,offsets)) > period/4:
        return None
    return period,offsets


def correction(x,time,offsets,period,data,slots):
    """Single unrounded alias step after projecting out ordinary optical/geometry errors.

    Increasing f_j by a/P adds 2π a (t/P mod 1) to each physical angle
    at the sample epochs for integer a, with a compensating phase at origin.
    Derivative with respect to this phase is the derivative of the actual
    coupled Snell ray. It includes harmonics and cross-rotor terms.
    """
    hit = model.forward_batch(x[None,:],times=time)[:,0]
    residual = data.ravel()-hit
    deriv = model.forward_batch(x+1e-22j*np.eye(18),times=time).imag/1e-22
    lifted = deriv[:,[j+6 for j in slots]]*(2*np.pi/period)*np.repeat(offsets,2)[:,None]
    nuisance = deriv[:,[*slots,*(j+3 for j in slots),*(j+6 for j in slots),*range(12,18)]]
    norms = np.linalg.norm(nuisance,axis=0)
    nuisance = nuisance[:,norms>0]/norms[norms>0]
    basis,values,_ = np.linalg.svd(nuisance,full_matrices=False)
    basis = basis[:,values>values[0]*1e-10]
    lifted -= basis@(basis.T@lifted)
    residual -= basis@(basis.T@residual)
    step,_,rank,_ = np.linalg.lstsq(lifted,residual,rcond=1e-8)
    if rank<len(slots) or not np.isfinite(step).all():
        return None
    return step


def repaired_charts(times,pairs,eps,profile,chart,*,diagnostics=None):
    """Propose a new chart from a candidate in a wrong near-periodic alias basin."""
    _,_,bands = geometry_witness._input(times,pairs,eps,chart,None)
    clock = sorted(bands)
    if len(clock)<9 or any(xlo>xhi or ylo>yhi for xlo,xhi,ylo,yhi in bands.values()):
        return
    lattice = clock_coordinates(clock)
    if lattice is None:
        return
    period,offsets = lattice
    if not any(offsets):
        return
    i = len(clock)//2
    ep = clock[i]
    time = np.array([float(t-ep) for t in clock])
    offset = np.array([float(u-offsets[i]) for u in offsets])
    period = float(period)
    cap = stock.PROFILES[profile][1]
    if period*float(cap)<=.5:
        return
    limits = [bands[t] for t in clock]
    data = np.array([[float((a+b)/2),float((c+d)/2)] for a,b,c,d in limits])
    widths = np.array([[float((b-a)/2),float((d-c)/2)] for a,b,c,d in limits])
    x,slots = centered_scanner(chart,float(ep))
    groups = [[j] for j in slots]
    def limit_blas():
        return model.threadpool_limits(limits=1,user_api="blas") if model.threadpool_limits else nullcontext()

    for _ in range(3):
        with limit_blas():
            x = model._fit(x,slots,groups,time,data,float(cap),iterations=30)
            step = correction(x,time,offset,period,data,slots)
            if step is None:
                return
            turns = np.rint(step)
            if diagnostics is not None:
                diagnostics.setdefault("alias_corrections",[]).append(step.tolist())
            if not turns.any() or np.any(np.abs(x[list(slots)]+turns/period)>float(cap)):
                return
            x[list(slots)] += turns/period
            # The coarse ticks anchor the phases at ep. Keeping the anchored
            # starting phase unchanged is exactly the turn jump used above.
            x = model._fit(x,slots,groups,time,data,float(cap),iterations=45)
            center_chart = model._chart(x,slots,float(ep),cap)
        yield center_chart
        with limit_blas():
            tight = model._fit(x,slots,groups,time,data,float(cap),iterations=55,tolerances=.90*widths)
            band_chart = model._chart(tight,slots,float(ep),cap)
        yield band_chart
