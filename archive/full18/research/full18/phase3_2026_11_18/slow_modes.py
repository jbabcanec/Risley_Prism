"""Observation-only rotor enumeration with coverage for near-coincident tones."""

from itertools import permutations

import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy.stats import qmc


def two_poles(times,center):
    """Estimate the two leading angular clocks with a real moment recurrence."""
    span=np.ptp(times)
    u=2*(times-times[0])/span-1
    z=center[:,0]+1j*center[:,1]
    coeff=ch.chebfit(u,z,13)
    modes=[]
    for phase in (-.3,0,.3):
        moments=np.array([ch.chebval(phase,ch.chebder(coeff,m=k))/1j**k for k in range(7)])
        a=np.array([moments[k:k+2] for k in (1,2)])
        b=moments[3:5]
        c=np.linalg.lstsq(np.r_[a.real,a.imag],-np.r_[b.real,b.imag],rcond=1e-10)[0]
        poles=np.roots([1,c[1],c[0]])/(np.pi*span)
        if max(abs(poles.imag))<.1/span:
            modes.append(np.sort(poles.real))
    return np.median(modes,axis=0) if modes else None


def split_seeds(times,center,starting_point):
    poles=two_poles(times,center)
    if poles is None:
        return []
    scale=max(np.max(abs(poles)),.05/np.ptp(times))
    if scale*np.ptp(times)>1.5 or 2.25*scale>3.5:
        return []
    ids=np.unique(np.round(np.linspace(0,len(times)-1,35)).astype(int))
    z=(center[:,0]+1j*center[:,1])[ids]
    t=times[ids]
    ranking={}
    for block in np.array_split(qmc.Sobol(3,scramble=True,seed=81).random_base2(16),64):
        f=np.sort((2*block-1)*(2.25*scale),axis=1)
        basis=np.exp((2j*np.pi)*f[:,None,:]*t[None,:,None])
        mean=basis.mean(axis=1)
        b=basis-mean[:,None,:]
        gram=b.conj().transpose(0,2,1)@b
        ampl=np.linalg.solve(gram+1e-12*np.eye(3),
                             (b.conj().transpose(0,2,1)@(z-z.mean()))[:,:,None])[:,:,0]
        dc=z.mean()-np.sum(mean*ampl,axis=1)
        mismatch=np.max(abs(np.sum(b*ampl[:,None,:],axis=2)-(z-z.mean())),axis=1)
        phase_error=np.sum(np.maximum(0.,abs(ampl.imag)-.32*abs(ampl.real)),axis=1)
        magnitude=np.maximum(abs(ampl).max(axis=1)-35,0)
        scores=mismatch+5e-5*phase_error+1e-5*magnitude
        # Cover the admissible signed clock region independently of the
        # paraxial error ordering, which nonlinear harmonics can reverse.
        cells=np.floor(f/scale*1.5).astype(int)
        for i,s in enumerate(scores):
            group=tuple(cells[i])
            if group not in ranking or s<ranking[group][0]:
                ranking[group]=(s,dc[i],f[i],ampl[i])
    records=sorted(ranking.values(),key=lambda a:a[0])
    best=[]
    for _,dc,f,a in records[:85]:
        for order in permutations(range(3)):
            best.append(starting_point(dc,f,a,order))
    return np.array(best)
