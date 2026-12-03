"""Slow-record proposals from band-wall signs and a smooth time basis."""

import numpy as np
from itertools import permutations
from scipy.optimize import least_squares, lsq_linear


def smooth_walls(data, times, epsilon):
    """Infer a shared wall displacement by projecting it off a smooth clock basis.

    This is an observation-only proposal. Its acceptance uses all the original
    measurement bands in the caller's physical checker.
    """
    data = np.asarray(data, dtype=float)
    times = np.asarray(times, dtype=float)
    eps = float(epsilon)
    if eps <= 0 or not np.ptp(times) or len(np.unique(times)) < 23:
        return None
    t = 2*(times-min(times))/np.ptp(times)-1
    design = np.polynomial.chebyshev.chebvander(t, 22)
    # Orthonormal columns give the same nested polynomial spaces with
    # stable projections; subtract the smooth part of the data only once.
    basis = np.linalg.qr(design, mode="reduced")[0]
    v = basis[:, :10]
    signs = np.sign(data-v@(v.T@data))
    for degree in range(9,23):
        v = basis[:, :degree+1]
        noise = data-v@(v.T@data)
        for _ in range(2):
            wall = signs-v@(v.T@signs)
            power = np.sum(wall*wall)
            if power <= 1e-12:
                return None
            amplitude = np.sum(wall*noise)/power
            center = data-amplitude*signs
            smooth = v@(v.T@center)
            signs = np.sign(data-smooth)
    if not .93*eps <= amplitude <= 1.02*eps or np.max(abs(smooth-center)) > .10*eps:
        return None
    return center


def slow_seeds(center, times):
    """Profile three *real* signed paraxial amplitudes and a DC for trial slow rotors."""
    from blind_fit import LOW,HIGH
    from scipy.stats import qmc
    z=center[:,0]+1j*center[:,1]
    scale=np.ptp(times)
    t=2*(times-times[0])/scale-1
    coef=np.polynomial.chebyshev.chebfit(t,z,12)
    dp=np.polynomial.chebyshev.chebval(t,np.polynomial.chebyshev.chebder(coef))
    d2=np.polynomial.chebyshev.chebval(t,np.polynomial.chebyshev.chebder(coef,2))
    curvature=np.quantile(abs((d2/dp).imag),.75)/(np.pi*scale)
    limit=min(3.5,max(.33/scale,4*curvature))
    subset=np.arange(0,len(times),8); target=z[subset]
    candidates=[]
    for u in np.array_split(qmc.Sobol(6,scramble=True,seed=310).random_base2(16),64):
        f=(2*u[:,:3]-1)*limit
        ph=(2*u[:,3:]-1)*np.pi/10
        basis=np.exp(1j*(2*np.pi*f[:,None,:]*times[None,subset,None]+ph[:,None,:]))
        mean=basis.mean(axis=1)
        a=basis-mean[:,None,:]
        gram=(a.conj().transpose(0,2,1)@a).real
        rhs=(a.conj().transpose(0,2,1)@(target-target.mean())).real
        powers=np.linalg.solve(gram+1e-9*np.eye(3),rhs[:,:,None])[:,:,0]
        dc=target.mean()-np.sum(powers*mean,axis=1)
        n=1.55;d=150.;g=8.5;lever=d+np.array([2.,1.,0.])*(g+3)
        wedges=powers/((n-1)*lever)
        validity=np.max(abs(wedges),axis=1)<.3
        distance=np.max(abs(np.sum(basis*powers[:,None,:],axis=2)+dc[:,None]-target),axis=1)
        for i in np.argsort(np.where(validity,distance,np.inf))[:12]:
            if not validity[i]:continue
            beam=np.array([dc[i].real,dc[i].imag])/(6+9/n+2*g+d)
            full=np.r_[f[i],wedges[i],ph[i],[n]*3,d,g,beam,0,0]
            candidates.append((distance[i],np.clip(full,LOW+1e-10,HIGH-1e-10)))
    candidates.sort(key=lambda v:v[0])
    out=[]
    for _,x in candidates:
        if len(out)==18:break
        fr=np.sort(x[:3])
        if all(max(abs(fr-np.sort(other[:3])))>limit/7 for other in out):
            out.append(x)
    return out


class MomentProfile:
    """Four bounded affine geometry coordinates profiled against slow trace moments."""

    def __init__(self, center, times, gain=2.0):
        from geometry_fiber import GEO, OPT
        from blind_fit import LOW,HIGH,forward_batch
        self.geo,self.opt=GEO,OPT
        self.forward=forward_batch
        self.qmid=(LOW[GEO]+HIGH[GEO])/2
        self.qrad=(HIGH[GEO]-LOW[GEO])/2
        m=22
        angles=np.pi*(np.arange(m)+.5)/m
        span=np.ptp(times)
        self.times=times[0]+(1+np.cos(angles))*span/2
        design=np.polynomial.chebyshev.chebvander(2*(times-times[0])/span-1,m-1)
        coefs=np.linalg.lstsq(design,center,rcond=None)[0]
        self.target=np.cos(angles[:,None]*np.arange(m))@coefs
        self.weights=np.minimum(gain**np.arange(m),1e6)
        self.proj=np.cos(np.arange(m)[:,None]*angles[None,:])*self.weights[:,None]/m
        self.cache=None

    def transform(self,v):
        m=len(self.times)
        return (self.proj @ v.reshape(m,-1)).reshape(2*m,-1)

    def at(self,opt):
        if self.cache and np.array_equal(opt,self.cache[0]):
            return self.cache[1:]
        full=np.empty(18);full[self.opt]=opt;full[self.geo]=self.qmid
        probes=np.broadcast_to(full,(5,18)).astype(complex).copy()
        probes[np.arange(1,5),self.geo]+=1e-22j*self.qrad
        f=self.forward(probes,times=self.times)
        B=self.transform(f[:,1:].imag/1e-22)
        b=self.transform((self.target.ravel()-f[:,0].real)[:,None])[:,0]
        g=np.linalg.lstsq(B,b,rcond=None)[0]
        if max(abs(g))>1:
            g=lsq_linear(B,b,bounds=(-1,1),method="bvls").x
        full[self.geo]+=g*self.qrad
        self.cache=(opt.copy(),full,B@g-b,B[:,abs(g)<1-1e-9])
        return self.cache[1:]

    def jac(self,opt):
        full,r,B=self.at(opt)
        probes=full+1e-22j*np.eye(18)[self.opt]
        J=self.transform(self.forward(probes,times=self.times).imag/1e-22)
        return J-B@np.linalg.lstsq(B,J,rcond=None)[0]

    def fit(self,seed,evaluations):
        from blind_fit import LOW,HIGH
        result=least_squares(lambda o:self.at(o)[1]*1e5,seed[self.opt],
                             jac=lambda o:self.jac(o)*1e5,bounds=(LOW[self.opt],HIGH[self.opt]),
                             x_scale="jac",ftol=5e-15,xtol=5e-15,gtol=1e-13,max_nfev=evaluations)
        return self.at(result.x)[0]


def propose_after_grid(pairs, eps, *, times, center=None, progress=None):
    """Return a numerical chart after the grid search, for independent point verification."""
    from blind_fit import forward_batch, starting_point,chart
    from boundary_fit import spectral_modes
    from boundary_fit_slow import curved_newton
    target=np.asarray(pairs,float)
    times=np.asarray(times,float)
    if center is None:
        center=smooth_walls(target,times,eps)
    if center is None:
        return None
    modes=spectral_modes(center,times)
    candidates=slow_seeds(center,times)+[starting_point(dc,f,a,o) for dc,f,a in modes for o in permutations(range(3))]
    def cost(x, reference):
        return max(abs(forward_batch(x[None,:],times=times)[:,0]-reference.ravel()))
    best=[]
    for gain,evals,keep in ((1.4,100,9),(2.,200,5),(2.4,450,3),(1.4,500,3),(1.,600,3)):
        model=MomentProfile(center,times,gain)
        ranked=[]
        for x in candidates:
            try:
                new=model.fit(x,evals)
                score=cost(new,center)
                ranked.append((score,new))
                if score<float(eps) and cost(new,target)<=float(eps):
                    return chart(new)
            except (ArithmeticError,ValueError,np.linalg.LinAlgError):
                continue
        ranked.sort(key=lambda item:item[0])
        if not ranked:
            return None
        best.extend(ranked[:3])
        if progress:
            progress(gain,[(s,x[:3].tolist()) for s,x in ranked[:3]])
        candidates=[x for _,x in ranked[:keep]]
    ids=np.unique(np.round(np.linspace(0,len(times)-1,37)).astype(int))
    for _,seed in sorted(best,key=lambda pair:pair[0])[:4]:
        x=curved_newton(seed,times[ids],center[ids],iterations=450,strong=12)
        if progress:
            progress("corrector",cost(x,center))
        if cost(x,target)<=float(eps):
            return chart(x)
    return None
