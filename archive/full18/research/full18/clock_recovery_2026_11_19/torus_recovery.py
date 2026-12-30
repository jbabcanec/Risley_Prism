"""Discover independent advances on a short two-dimensional sample lattice.

At times t_i = epoch + H n_i + g l_i, each rotor contributes its two
advances H f and g f modulo one. A sparse planar FFT and joint variable
projection initialize the two phases. Full Snell fitting and per-shaft
integer realization then produce a scanner for all-row witness replay.
"""
from contextlib import nullcontext
from fractions import Fraction as Q
from math import gcd, lcm

import numpy as np
from scipy.fft import fft2, fftfreq, next_fast_len
from scipy.optimize import least_squares

if __package__:
    from .clock_theory import native_chart_at_zero
    from .phase_lift import _all_bands, bench, clock_coordinates
    from .clock_winding import WindingBudgetExceeded, _bezout, phase_box_rate
    from .coset_recovery import _fit_cosets, centered_chart
else:
    from clock_theory import native_chart_at_zero
    from phase_lift import _all_bands, bench, clock_coordinates
    from clock_winding import WindingBudgetExceeded, _bezout, phase_box_rate
    from coset_recovery import _fit_cosets, centered_chart


def clock_plane(clock):
    """Return exact t_i−epoch = H n_i + g l_i with small integer coordinates."""
    if len(clock)<2:
        return None
    clock = tuple(map(Q,clock))
    cadence,indices,_,epoch = clock_coordinates(clock)
    elapsed = [t-epoch for t in clock]
    denominator = 1
    for t in elapsed:
        denominator = lcm(denominator,t.denominator)
        if denominator.bit_length()>256:
            return None
    ticks = [int(t*denominator) for t in elapsed]
    common = gcd(*ticks)
    fine = Q(common,denominator)
    coarse = round(cadence/fine)
    if coarse<2:
        return None
    residual = [t//common-coarse*n for t,n in zip(ticks,indices)]
    # Compute a basis of the actual sampled row lattice. Otherwise the FFT
    # can select a dual-lattice representative with no physical motor lift.
    tick_gcd = gcd(*indices)
    indices = [n//tick_gcd for n in indices]
    divisor,representative = 0,0
    for n,l in zip(indices,residual):
        divisor,old,new = _bezout(divisor,abs(n))
        representative = old*representative+new*(l if n>=0 else -l)
        if divisor==1:
            break
    divisor = gcd(*(l-representative*n for n,l in zip(indices,residual)))
    if not divisor:
        return None
    representative = (representative+divisor//2)%divisor-divisor//2
    period = (tick_gcd*coarse+representative)*fine
    if period<=0:
        return None
    residual = [(l-representative*n)//divisor for n,l in zip(indices,residual)]
    if max(indices)-min(indices)>2048 or max(residual)-min(residual)>2048:
        return None
    return (period,divisor*fine),np.column_stack((indices,residual)),epoch


def _tones(features,data,count):
    """Matching pursuit on a 2D FFT plus joint continuous variable projection."""
    shifted = features-features.min(axis=0)
    shape = tuple(next_fast_len(4*(1+int(s))) for s in shifted.max(axis=0))
    if shape[0]*shape[1] > 2**20:
        return None
    args = tuple(shifted.T)
    mask = np.zeros(shape)
    mask[args] = 1.
    window = fft2(mask)
    norms = np.sqrt(np.maximum(0.,len(data)-abs(window)**2/len(data)))
    usable = norms>1e-5*np.sqrt(len(data))
    z = data[:,0]+1j*data[:,1]
    residual = z-z.mean()
    phases = np.empty((0,2))
    for _ in range(count):
        samples = np.zeros(shape,dtype=complex)
        samples[args] = residual
        spectral = abs(fft2(samples))
        score = np.divide(spectral,norms,out=np.zeros_like(spectral),where=usable)
        peak = np.unravel_index(np.argmax(score),shape)
        if not score[peak] > 1e-10:
            return None
        guess = np.vstack((phases,[fftfreq(size)[idx] for size,idx in zip(shape,peak)]))
        def linear(x):
            angles = features@x.reshape(-1,2).T
            vectors = np.exp(2j*np.pi*angles)
            design = np.column_stack((np.ones(len(z)),vectors))
            amp = np.linalg.lstsq(design,z,rcond=1e-12)[0]
            return z-design@amp,amp
        def objective(x):
            error,_ = linear(x)
            return np.r_[error.real,error.imag]
        fit = least_squares(objective,guess.ravel(),max_nfev=35,x_scale="jac")
        phases = fit.x.reshape(-1,2)
        residual,amp = linear(fit.x)
    return phases.T,amp


def _stream(times,pairs,eps,profile,diagnostics):
    capacity,cap = {"pair":(2,bench.bounds.SLOW_CAP),"triple":(3,bench.bounds.FAST_CAP)}[profile]
    clock,data,widths = _all_bands(times,pairs,Q(eps))
    if len(clock)<4*capacity+2:
        return
    plane = clock_plane(clock)
    if plane is None:
        return
    generators,features,epoch = plane
    scale = np.ptp(features,axis=0)
    if generators[0]*cap<=Q(1,2) or generators[1]*int(scale[1])*cap<=1:
        return
    rows = bench._spread(len(clock),200)
    sparse = features[rows]
    spectrum = _tones(sparse,data[rows],capacity)
    if spectrum is None:
        return
    phases,amp = spectrum
    # Unique labels allow equal coarse advances on distinct fine advances.
    labels = np.arange(1,capacity+1,dtype=float)
    time_radius = max(abs(clock[0]),abs(clock[-1]))
    if diagnostics is not None:
        diagnostics.update(torus_generators=[str(g) for g in generators],
                           torus_spans=scale.tolist(),torus_fits=0)
    for seed,slots,tied in bench._seeds((amp[0],labels,amp[1:]),capacity):
        if len(tied)!=capacity:
            continue
        order = [int(seed[j])-1 for j in slots]
        point,fitted,error = _fit_cosets(seed,slots,order,sparse,data[rows],phases)
        if diagnostics is not None:
            diagnostics["torus_fits"] += 1
        rates_hz = {}
        phase_bands = {}
        for j,k,phase in zip(slots,order,fitted.T):
            radius = min(.04,max(1e-8,max(error,np.median(widths))/(2*np.pi*max(abs(amp[1+k]),1e-9))))
            bands = [(Q(float(a-radius/extent)),Q(float(a+radius/extent)))
                     for a,extent in zip(phase,np.maximum(scale,1))]
            try:
                rate = phase_box_rate(generators,bands,(-cap,cap),milliseconds=150)
            except WindingBudgetExceeded:
                if diagnostics is not None:
                    diagnostics["torus_timeouts"] = 1 + diagnostics.get("torus_timeouts",0)
                break
            if rate is None:
                break
            rates_hz[j] = rate
            phase_bands[j] = bands
            point[j] = float(rate)
        else:
            yield native_chart_at_zero(point,slots,rates_hz,epoch,time_radius,cap)
            yield from centered_chart(point,slots,rates_hz,generators,phase_bands,epoch,time_radius,cap)
            if time_radius > 2**45:
                continue
            elapsed = np.array([float(t-epoch) for t in clock])
            refined = bench._fit(point,slots,tied,elapsed,data,float(cap),iterations=65,tolerances=.8*widths)
            yield bench._chart(refined,slots,float(epoch),cap)


def proposed_torus(times,pairs,eps,profile,*,diagnostics=None):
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
