"""Stock scanner proposals for interleaved clocks with widely separated offsets."""
from contextlib import nullcontext
from fractions import Fraction as Q

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .clock_theory import native_chart_at_zero
    from .phase_lift import _all_bands, bench
    from .clock_winding import WindingBudgetExceeded, centered_phase_rate, phase_box_rate
else:
    from clock_theory import native_chart_at_zero
    from phase_lift import _all_bands, bench
    from clock_winding import WindingBudgetExceeded, centered_phase_rate, phase_box_rate
import multicoset


def centered_chart(point,slots,rates,generators,bands,epoch,time_radius,cap):
    """Yield one physical chart if a better-centered winding realization was found."""
    updated = {j:centered_phase_rate(generators,bands[j],(-cap,cap),rates[j],milliseconds=150)[0]
               for j in slots}
    if updated!=rates:
        yield native_chart_at_zero(point,slots,updated,epoch,time_radius,cap)


def _fit_cosets(seed, slots, order, features, target, initial):
    """Fit rotor phases of each interlace and their shared advance per period."""
    base = seed.copy()
    base[:3] = 0
    slots = np.asarray(slots)
    params = np.r_[slots+3, slots+6, np.arange(12,18)]
    slope_lo,slope_hi = [np.tan(np.deg2rad(float(bench.bounds.WEDGE_DEGREES + sign *
                        bench.bounds.WEDGE_TOLERANCE))) for sign in (-1,1)]
    shape = (features.shape[1], len(slots))
    phase_count = np.prod(shape)
    def screen(x):
        points = np.atleast_2d(x)
        count,samples = len(points),len(features)
        advance = points[:,:phase_count].reshape(count,*shape)
        optics = np.broadcast_to(base, (count,samples,18)).astype(points.dtype,copy=True)
        optics[:,:,params] = points[:,None,phase_count:]
        optics[:,:,6+slots] += 2*np.pi*(features @ advance)
        return bench.forward_batch(optics.reshape(-1,18),times=np.zeros(1)).T.reshape(count,-1)
    def residual(x):
        return screen(x)[0]-target.ravel()
    def jac(x):
        return screen(x+1e-22j*np.eye(len(x))).imag.T/1e-22
    phases = initial[:,order].ravel()
    start = np.r_[phases, seed[params]]
    low = np.r_[phases-.15, np.full(len(slots),slope_lo), np.full(len(slots),-8*np.pi),
                50.,2.,-bench.BEAM,-bench.BEAM,-5.,-5.]
    high = np.r_[phases+.15, np.full(len(slots),slope_hi), np.full(len(slots),8*np.pi),
                 200.,15.,bench.BEAM,bench.BEAM,5.,5.]
    fit = least_squares(residual,np.clip(start,low,high),bounds=(low,high),jac=jac,
                        max_nfev=75,x_scale="jac",ftol=1e-12,xtol=1e-12,gtol=1e-12)
    base[params] = fit.x[phase_count:]
    return base,fit.x[:phase_count].reshape(shape),max(abs(fit.fun))


def _stream(times,pairs,eps,profile,diagnostics):
    capacity,cap = {"pair":(2,bench.bounds.SLOW_CAP),"triple":(3,bench.bounds.FAST_CAP)}[profile]
    clock,data,widths = _all_bands(times,pairs,Q(eps))
    layout = multicoset._clock(clock,capacity)
    if not layout:
        return
    count, period = layout
    if count < 2 or cap*period/count <= Q(1,2):
        return
    # The single-cadence proposal handles small timing offsets more cheaply.
    if __package__:
        from .phase_lift import clock_coordinates
    else:
        from phase_lift import clock_coordinates
    _,_,offsets,_ = clock_coordinates(clock)
    if cap*(max(offsets)-min(offsets)) <= 1:
        return
    generators = [period, *(t-clock[0] for t in clock[1:count])]
    blocks = min(len(clock)//count,96)
    observed = data[:,0]+1j*data[:,1]
    fit = multicoset._aliased_rates(observed,count,blocks,capacity+1)
    if fit is None:
        return
    rates, coeff = fit
    if len(rates) != capacity or min(abs(coeff[:,0])) < 1e-10:
        return
    dc = np.mean(observed[:count*blocks:count] -
                 np.exp(2j*np.pi*np.arange(blocks)[:,None]*rates)@coeff[:,0])
    initial = np.vstack((rates,np.angle(coeff[:,1:]/coeff[:,0,None]).T/(2*np.pi)))
    rows = bench._spread(len(clock),200)
    features = np.column_stack((rows//count, (rows[:,None]%count)==np.arange(1,count)))
    target = data[rows]
    time_radius = max(abs(clock[0]),abs(clock[-1]))
    scales = np.maximum(1,np.max(abs(features),axis=0))
    seeds = bench._seeds((dc,rates,coeff[:,0]),capacity)
    if diagnostics is not None:
        diagnostics.update(interlaced_generators=len(generators),interlaced_fits=0)
    for x,slots,tied in seeds:
        if len(tied) != capacity:
            continue
        order = [np.argmin(abs(rates-x[j])) for j in slots]
        point,phases,residual = _fit_cosets(x,slots,order,features,target,initial)
        if diagnostics is not None:
            diagnostics["interlaced_fits"] += 1
        # Widths guide discovery only. An empty phase box does not exclude a workpiece.
        component = max(np.median(widths),residual,1e-9)
        rates_hz = {}
        phase_bands = {}
        for j,mode,col in zip(slots,order,phases.T,strict=True):
            radius = min(.02, max(1e-10,component/(2*np.pi*abs(coeff[mode,0]))))
            band = [(Q(float(a))-Q(float(radius/s)),Q(float(a))+Q(float(radius/s)))
                    for a,s in zip(col,scales)]
            try:
                f = phase_box_rate(generators,band,(-cap,cap),milliseconds=150)
            except WindingBudgetExceeded:
                if diagnostics is not None:
                    diagnostics["interlaced_timeouts"] = 1 + diagnostics.get("interlaced_timeouts",0)
                break
            if f is None:
                break
            rates_hz[j] = f
            phase_bands[j] = band
            point[j] = float(f)
        else:
            yield native_chart_at_zero(point,slots,rates_hz,clock[0],time_radius,cap)
            if time_radius <= 2**45:
                elapsed = np.array([float(t-clock[0]) for t in clock])
                refined = bench._fit(point,slots,tied,elapsed,data,float(cap),
                                     iterations=65,tolerances=.8*widths)
                yield bench._chart(refined,slots,float(clock[0]),cap)
            yield from centered_chart(point,slots,rates_hz,generators,phase_bands,clock[0],time_radius,cap)


def proposed_interlaced(times,pairs,eps,profile,*,diagnostics=None):
    stream = _stream(times,pairs,eps,profile,diagnostics)
    try:
        while True:
            with (bench.threadpool_limits(limits=1,user_api="blas") if bench.threadpool_limits else nullcontext()):
                try:
                    chart = next(stream)
                except StopIteration:
                    return
            yield chart
    finally:
        stream.close()
