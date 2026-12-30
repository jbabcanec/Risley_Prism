"""Mixed-precision correction of a nearly feasible rational stock scanner.

Residuals, their relative scales, clock and parameter updates use unrounded
input rationals and higher-precision Snell enclosures. A binary64
rank-revealing Jacobian supplies a direction only. No injectivity assumption
is made: a direction is kept if it reduces the original band violations.
"""
from fractions import Fraction as Q

import numpy as np
from scipy.linalg import qr

if __package__:
    from . import range_bound as bounds
else:
    import range_bound as bounds
from blind_fit import forward_batch
from timed_trace import trace_rays


def _columns(chart,slots,tied):
    """Native grouped v, signed r, p, launch and geometry directions."""
    groups = [tuple(f"v{j+1}" for j in members) for members in tied]
    groups += [(f"{key}{j+1}",) for key in "rp" for j in slots]
    groups += [(key,) for key in ("d","g","tx","ty","bx","by")]
    return groups


def _jacobian(chart, clock, groups):
    labels = [f"{a}{j}" for a in "vrpn" for j in (1,2,3)]+["d","g","tx","ty","bx","by"]
    x = np.array([float(chart[k]) for k in labels])
    chain = np.ones(18)
    chain[:3] = 20/(np.pi*(1+x[:3]**2))
    chain[6:9] = 2/(1+x[6:9]**2)
    x[:3] = 20/np.pi*np.arctan(x[:3])
    x[6:9] = 2*np.arctan(x[6:9])
    directions = np.zeros((len(groups),18))
    for i,group in enumerate(groups):
        for key in group:
            j = labels.index(key)
            directions[i,j] = chain[j]
    return forward_batch(x+directions*1e-22j,times=np.array(clock,dtype=float)).imag/1e-22


def _errors(chart, clock, bands, bits):
    result = trace_rays(clock,chart,bits)
    if result is None:
        return None
    offsets = []
    levels = []
    for time,hit in zip(clock,result[0]):
        for v,(lo,hi) in zip(hit,bands[time]):
            # Aim at the central half of the band, leaving room for undetected
            # curvature. Changes elsewhere must still reduce the true violation.
            mid, width = (lo+hi)/2,(hi-lo)/2
            x = v.midpoint
            offset = max(mid-width/2,min(x,mid+width/2))-x
            offsets.append(offset)
            levels.append(max(Q(0),lo-v.lower,v.upper-hi))
    return offsets,levels


def _step(derivative,offsets,levels):
    scale = max(map(abs,offsets))
    if not scale:
        return None
    y = np.array([float(v/scale) for v in offsets])
    cols = np.max(abs(derivative),axis=0)
    cols[cols==0] = 1.
    matrix = derivative/cols
    _,r,pivots = qr(matrix.T,pivoting=True,mode="economic")
    diag = abs(np.diag(r))
    rank = np.count_nonzero(diag > (diag.max()*1e-13 if len(diag) else 0.))
    if not rank:
        return None
    # Geometrically independent rows and the largest present wall errors.
    # Retain redundant rows on small overdetermined fits for stability.
    selected = np.union1d(pivots[:min(4*rank,len(y))],
                          sorted(range(len(y)),key=levels.__getitem__,reverse=True)[:2*rank])
    dx = np.linalg.lstsq(matrix[selected],y[selected],rcond=2e-14)[0]/cols
    if not np.isfinite(dx).all():
        return None
    return [scale*Q.from_float(float(v)) for v in dx]


def refined_charts(chart,clock,bands,slots,tied,cap):
    """Try a finite number of corrections at the active rational band scale."""
    groups = _columns(chart,slots,tied)
    if not groups:
        return
    widths = [hi-lo for t in clock for lo,hi in bands[t] if hi>lo]
    if not widths:
        return  # exact equality has an independent algebraic route
    smallest = min(widths)
    need = smallest.denominator.bit_length()-smallest.numerator.bit_length()
    # Bound acceleration cost independently of the exact decision path.
    # The stock receipt can adapt further. This is an explicit work budget.
    bits = min(512,max(96,need+64))
    domain = bounds.stock_domain(tuple(j+1 for j in slots),
                                 tuple(1 if chart[f"r{j+1}"]>0 else -1 for j in slots),
                                 cap,bits=bits)
    from fast_yes import _spread
    rows = _spread(len(clock),64)
    sample = [clock[i] for i in rows]
    state = _errors(chart,sample,bands,bits)
    if state is None:
        return
    for _ in range(12):
        offsets,levels = state
        worst = max(levels)
        if worst==0:
            if len(sample)==len(clock):
                yield chart
                return
            full = _errors(chart,clock,bands,bits)
            if full is None:
                return
            if max(full[1])==0:
                yield chart
                return
            missed = sorted(range(len(clock)),key=lambda i:max(full[1][2*i:2*i+2]),reverse=True)[:8]
            sample = sorted(set(sample)|{clock[i] for i in missed})
            state = _errors(chart,sample,bands,bits)
            if state is None:
                return
            continue
        if worst > Q(1,100000):
            return  # candidate has not reached a narrow local neighborhood
        step = _step(_jacobian(chart,sample,groups),offsets,levels)
        if step is None:
            return
        for denominator in (1,2,4,8):
            candidate = chart.copy()
            for keys,movement in zip(groups,step):
                for key in keys:
                    axis = domain.axes[key]
                    change = movement/denominator
                    # Round after every full update before the next trace:
                    # outside arithmetic precision smaller changes are unobservable.
                    point = Q(round((chart[key]+change)*2**bits),2**bits)
                    candidate[key] = max(axis.inner_lo,min(axis.inner_hi,point))
            trial = _errors(candidate,sample,bands,bits)
            if trial is not None and max(trial[1]) < worst:
                chart,state = candidate,trial
                break
        else:
            return
