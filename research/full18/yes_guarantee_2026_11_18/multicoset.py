"""Shared-pole spectral proposals for a union of uniformly spaced clock sequences.

The periodic sampling geometry is tested in exact rational arithmetic. A
block-Hankel pencil estimates signed rates modulo a common cadence; the phase
across cosets then scores every retained in-band lift. The search budgets,
rank choice and spectral amplitude model are heuristic.
"""
from fractions import Fraction as Q
from itertools import product
from math import ceil, floor

import numpy as np
from scipy.optimize import least_squares


MAX_COSETS = 12
MAX_LIFTS = 8192
MAX_COMBINATIONS = 3


def _clock(clock,capacity):
    for k in range(1,min(MAX_COSETS,len(clock)//(2*capacity+3))+1):
        h = clock[k]-clock[0]
        if h>0 and all(clock[i+k]-clock[i]==h for i in range(len(clock)-k)):
            return k,h
    return None


def _aliased_rates(z,k,n,rank):
    """Use the shared recurrence of every coset, in dimensionless cycles."""
    rows = z[:k*n].reshape(n,k).T
    length = n//2
    windows = [np.lib.stride_tricks.sliding_window_view(row,length).T for row in rows]
    left = np.vstack([w[:,:-1] for w in windows])
    right = np.vstack([w[:,1:] for w in windows])
    u,s,v = np.linalg.svd(left,full_matrices=False)
    if s[0]==0:
        return None
    rank = min(rank,np.count_nonzero(s>s[0]*1e-11))
    if rank<2:
        return None
    shift = u[:,:rank].conj().T@right@v[:rank].conj().T/s[:rank][None,:]
    poles = np.linalg.eigvals(shift)
    # One near-unit constant pole belongs to the static launch and geometry.
    poles = np.delete(poles,np.argmin(abs(poles-1)))
    poles = poles[(abs(poles)>.70)&(abs(poles)<1.4)]
    if not len(poles):
        return None
    seed = np.angle(poles)/(2*np.pi)
    cycles = np.arange(n)
    def regress(freq):
        matrix = np.exp(2j*np.pi*cycles[:,None]*np.r_[0.,freq])
        coeff = np.linalg.lstsq(matrix,rows.T,rcond=1e-11)[0]
        return rows.T-matrix@coeff,coeff
    def residual(freq):
        d,_ = regress(freq)
        return np.r_[d.real.ravel(),d.imag.ravel()]
    fit = least_squares(residual,seed,bounds=(seed-.15,seed+.15),max_nfev=25)
    _,coeff = regress(fit.x)
    return fit.x,coeff[1:]


def modes(clock,data,epoch,capacity,cap,diagnostics=None):
    """Yield ranked, bounded aliases, followed by the caller's ordinary search."""
    info = {} if diagnostics is None else diagnostics
    info.update({"max_cosets":MAX_COSETS,"max_lifts_per_rate":MAX_LIFTS,
                 "max_returned_combinations":MAX_COMBINATIONS,"lifts_truncated":False,
                 "combinations_truncated":False})
    geometry = _clock(clock,capacity)
    if geometry is None:
        info["clock_recognized"] = False
        return
    k,h = geometry
    info.update({"clock_recognized":True,"cosets":k,"period":str(h)})
    if cap*h/k <= Q(1,2):
        return  # use the ordinary signed spectral estimator on denser clocks
    # Use a finite contiguous sequence in each coset for the common recurrence.
    n = min(len(clock)//k,96)
    z = data[:,0]+1j*data[:,1]
    offsets = np.array([float(t-clock[0]) for t in clock[:k]])
    time = np.array([float(t-epoch) for t in clock])
    shortlist = []
    for rank in sorted({capacity+1,min(n//2,2*capacity+1)}):
        fit = _aliased_rates(z,k,n,rank)
        if fit is None:
            continue
        aliased,coeff = fit
        power = np.linalg.norm(coeff,axis=1)
        order = np.argsort(-power)
        eligible = [j for j in order if power[j]>power[order[0]]*.03][:capacity]
        options = []
        for j in eligible:
            w = aliased[j]
            lo,hi = ceil(-float(cap*h)-w),floor(float(cap*h)-w)
            if lo>hi:
                break
            if hi-lo+1>MAX_LIFTS:
                info["lifts_truncated"] = True
                # Bound work while still proposing aliases across the band.
                indices = np.linspace(lo,hi,MAX_LIFTS).round()
            else:
                indices = np.arange(lo,hi+1)
            lifted = (indices+w)/float(h)
            factors = np.exp(-2j*np.pi*lifted[:,None]*offsets)
            coherence = abs(factors@coeff[j])
            if k==1:
                top = [np.argmin(abs(lifted))]
            else:
                top = np.argsort(-coherence,kind="stable")[:min(3,len(lifted))]
                if len(lifted)>len(top):
                    info["combinations_truncated"] = True
            options.append(lifted[top])
        if not options or len(options)!=len(eligible):
            continue
        for assignment in product(*options):
            rates = np.array(assignment)
            design = np.exp(2j*np.pi*time[:,None]*np.r_[0.,rates])
            weights = np.linalg.lstsq(design,z,rcond=1e-11)[0]
            score = np.linalg.norm(design@weights-z)
            shortlist.append((score,weights[0],rates,weights[1:]))
    used = []
    info["scored_combinations"] = len(shortlist)
    for _,dc,rates,amp in sorted(shortlist,key=lambda x:x[0]):
        if any(len(r)==len(rates) and max(abs(np.sort(rates)-r))*float(h)<.01 for r in used):
            continue
        if len(used)>=MAX_COMBINATIONS:
            info["combinations_truncated"] = True
            break
        used.append(np.sort(rates))
        yield dc,rates,amp
