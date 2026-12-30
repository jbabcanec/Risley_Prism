"""Fit geometric arclength profiles and then optimize the exact optical set.

No time is inferred on observations. The trial arc carries its own physical
arclength, differentiated including changes of the metric with parameters.
"""
from functools import lru_cache
from itertools import permutations
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from research.full18.geometric_inverse_2026_12_22 import landmarks as lm, free
from research.full18.window_inverse_2026_12_22.propose import _thread

TAU=2*np.pi


def _profile(z):
    s=np.r_[0,np.cumsum(abs(np.diff(z)))]
    if s[-1]<=0:
        return None
    s=s/s[-1]
    u=np.linspace(0.,1.,801)
    y=np.interp(u,s,z)
    # Spatial smoothing reduces the excess length of pixel-scale zigzags.
    sigma=min(2.2,1100./len(z))
    h=gaussian_filter1d(y,sigma,mode="nearest")
    h[0],h[-1]=y[0],y[-1]
    t=np.r_[0,np.cumsum(abs(np.diff(h)))]
    return np.interp(u,t/t[-1],h)


def _anchors(y):
    def end(z):
        a=z[1:7]-z[0]
        if abs(a[-1])<1.e-12:
            return 1.
        d=a/a[-1]
        b=np.linalg.lstsq(np.column_stack([d.real,d.real**2]),d.imag,rcond=1.e-6)[0]
        v=a[-1]*(1+1j*b[0])
        return v/abs(v)
    a,b=y[0],y[-1]
    i=np.minimum(abs(y-a),abs(y-b)).argmax()
    return a,b,end(y),-end(y[::-1]),y[i]


def _profile_score(z,y):
    """Register a complex batch by translation, rotation and positive scale."""
    s=np.abs(np.diff(z,axis=1)).cumsum(axis=1)
    s=s/np.maximum(s[:,-1:],1.e-12)*(len(y)-1)
    ix=np.floor(s).astype(np.int32).clip(0,len(y)-2)
    v=np.empty_like(z)
    v[:,0]=y[0]
    v[:,1:]=y[ix]+(s-ix)*(y[ix+1]-y[ix])
    a=z.mean(axis=1)
    b=v.mean(axis=1)
    u=z-a[:,None]
    scale=(u.conj()*v).sum(axis=1)/np.maximum(1.e-20,(abs(u)**2).sum(axis=1))
    off=b-scale*a
    dis=abs(scale[:,None]*z+off[:,None]-v)
    score=np.sqrt((dis*dis).mean(axis=1))+.15*dis.max(axis=1)
    return score,scale,off


@lru_cache(maxsize=4)
def _dictionary(k,cap,detail):
    g=lm._grid(k,cap,detail)
    # Fixed locations only on the proposed phase segment.
    basis=np.exp(1j*TAU*np.linspace(0,1,59)[None,:,None]*g[:,None,:])
    return g,basis


def _starts(y,k,r,cap,detail):
    anchors=_anchors(y)
    g,basis=_dictionary(k,cap,detail)
    # The third point can occur anywhere on a candidate phase segment.
    # Its position in the spatial profile does not select the trial phase.
    cuts=np.array([.5]) if k==2 else np.arange(1,17)/17
    pool=[]
    for cut in np.unique(cuts):
        with np.errstate(divide="ignore",invalid="ignore"):
            c,ok=lm.linear(g,anchors,np.full(len(g),cut))
        idx=np.flatnonzero(ok & (abs(c).max(axis=1)<2.5*r))
        for start in range(0,len(idx),1700):
            i=idx[start:start+1700]
            z=np.einsum('ijk,ik->ij',basis[i],c[i])
            score,scale,off=_profile_score(z,y)
            for j in np.argsort(score)[:8]:
                m=i[j]
                v=c[m]*scale[j]
                if np.max(abs(v))<3*r:
                    pool.append((score[j],g[m],v,off[j]))
    pool.sort(key=lambda q:q[0])
    return pool


def _geometry(z,D,y):
    """Residual and total derivative at fixed relative geometric arclength."""
    v=np.diff(z)
    length=abs(v)
    s=np.r_[0.,np.cumsum(length)]
    if not s[-1]>1.e-14:
        raise ArithmeticError("zero model length")
    u=v/np.maximum(length,1.e-16)
    ds=(u.conj()[:,None]*np.diff(D,axis=0)).real
    ds=np.vstack((np.zeros(D.shape[1]),np.cumsum(ds,axis=0)))
    # Material derivative of the point having the same arclength fraction.
    q=s/s[-1]
    shift=q[:,None]*ds[-1]-ds
    tangent=np.r_[u[0],u[1:]+u[:-1],u[-1]]
    tangent/=np.maximum(abs(tangent),1.e-12)
    J=D+tangent[:,None]*shift
    obs=np.interp(q,np.linspace(0.,1.,len(y)),y)
    w=np.sqrt(np.r_[length[0],length[1:]+length[:-1],length[-1]]/s[-1])
    w[[0,-1]]+=.17
    return (z-obs)*w,J*w[:,None]


def _fit(y,f,c,o,r,steps):
    t=np.linspace(-.5,.5,181)[:,None]
    k=len(f)
    v=np.r_[o,c*np.exp(.5j*TAU*f)]
    trust=np.r_[np.ones(2+2*k)*.45*r,np.ones(k)*.28]
    best=(np.inf,None,None,None)
    for _ in range(steps):
        B=np.exp(1j*TAU*t*f)
        G=np.column_stack((np.ones(len(t)),B))
        z=G@v
        D=np.column_stack((G,1j*G,1j*TAU*t*B*v[1:]))
        d,A=_geometry(z,D,y)
        score=np.linalg.norm(d)
        if score<best[0]:
            best=score,f,v[1:]*np.exp(-.5j*TAU*f),v[0]
        size=np.linalg.norm(A,axis=0)+1.e-10
        A=A/size
        reg=.00015+(.32*score/(size*trust))**2
        h=np.linalg.solve((A.conj().T@A).real+np.diag(reg),(A.conj().T@d).real)/size
        h=h/max(1.,np.max(abs(h)/trust))
        f=f-h[2*k+2:]
        v=v-h[:k+1]-1j*h[k+1:2*k+2]
        if np.max(abs(h)/trust)<5.e-5:
            break
    return best


def _smooth(z):
    a=np.diff(z)
    if len(a)<5:
        return np.inf
    d=abs(np.diff(a))
    return np.mean(d)/np.maximum(1.e-12,np.mean(abs(a)))


def _smoothed(y,neighbors=9):
    z=lm.zz(y)
    dst,ix=cKDTree(y).query(y,k=neighbors)
    v=z[ix]-z[:,None]
    h=(v*v).sum(axis=1)
    n=np.exp(.5j*np.angle(h))
    strength=abs(h)/np.maximum(1.e-12,(abs(v)**2).sum(axis=1))
    w=v/n[:,None]
    a=w.real/dst[:,-1,None]
    A=np.stack((np.ones_like(a),a,a*a),axis=2)
    b=np.einsum('ijk,ij->ik',A,w.imag)
    x=np.linalg.solve(np.einsum('ijk,ijl->ikl',A,A)+1.e-5*np.eye(3)[None],b[:,:,None])[:,0,0]
    x[strength<.7]=0.
    return lm.xy(z+1j*n*x)


def _profiles(guide):
    options=[]
    for j in (0,9,15):
        if j and len(guide)<j:
            continue
        q=guide if not j else _smoothed(guide,j)
        for ridge in (False,True):
            z=_thread(q,ridge=ridge)
            if len(z)<12:
                continue
            p=_profile(z)
            if p is not None:
                # Geometric roughness and total path coverage.
                length=np.sum(abs(np.diff(p)))
                gap=np.max(abs(np.diff(z)))
                score=_smooth(p)+min(.5,8*gap/length)
                options.append((score,p))
    kept=[]
    for score,p in sorted(options,key=lambda item:item[0]):
        if all(min(np.linalg.norm(a-p),np.linalg.norm(a-p[::-1]))>.012*np.linalg.norm(p-p.mean()) for a in kept):
            kept.append(p)
        if len(kept)==3:
            break
    return kept


def _choose(pool,n):
    out=[]
    for v in sorted(pool,key=lambda t:t[0]):
        if v[1] is None:
            continue
        f=np.sort(v[1])
        if any(min(np.max(abs(f-np.sort(s*u[1]))) for s in (1,-1))<.025 for u in out):
            continue
        out.append(v)
        if len(out)>=n:
            break
    return out


def _add(y,f,c,o,cap):
    """Select a new vector by its *shape* derivative, including arclength drift."""
    t=np.linspace(-.5,.5,171)[:,None]
    v=np.r_[o,c*np.exp(.5j*TAU*f)]
    B=np.exp(1j*TAU*t*f)
    G=np.column_stack((np.ones(len(t)),B))
    grid=np.arange(-cap,cap+.001,.25)
    grid=grid[(abs(grid)>.01)&(abs(grid[:,None]-f).min(axis=1)>.17)]
    if len(grid)<1:
        return []
    atom=np.exp(1j*TAU*t*grid)
    D=np.column_stack((G,1j*G,1j*TAU*t*B*v[1:],atom,1j*atom))
    d,A=_geometry(G@v,D,y)
    mat=np.vstack((A.real,A.imag))
    b=np.r_[d.real,d.imag]
    n=len(grid)
    U=np.linalg.qr(mat[:,:-2*n],mode="reduced")[0]
    Q=mat[:,-2*n:]
    Q=Q-U@(U.T@Q)
    h=Q.T@b
    c1,c2=Q[:,:n],Q[:,n:]
    a=(c1*c1).sum(axis=0)+.004
    m=(c1*c2).sum(axis=0)
    e=(c2*c2).sum(axis=0)+.004
    x=(e*h[:n]-m*h[n:])/(a*e-m*m)
    q=(a*h[n:]-m*h[:n])/(a*e-m*m)
    gain=x*h[:n]+q*h[n:]
    add=[]
    for _ in range(min(3,len(gain))):
        i=gain.argmax()
        if gain[i]<=0:
            break
        g=grid[i]
        add.append((np.r_[f,g],np.r_[c,-(x[i]+1j*q[i])*np.exp(-.5j*TAU*g)],o))
        gain[abs(grid-g)<.6]=-1
    return add


def _seeds(profiles,k,r,cap=5,detail=4,prior=None):
    candidates=[]
    for y in profiles:
        coarse=_starts(y,k,r,cap,detail)
        initial=[(f,c,o) for _,f,c,o in _choose(coarse,18)]
        if prior:
            for _,f,c,o in prior[:4]:
                try:
                    initial.extend(_add(y,f,c,o,cap))
                    er,b,a,shift=_fit(y,-f,c*np.exp(1j*TAU*f),o,r,4)
                    if er<.5*r:
                        initial.extend(_add(y,b,a,shift,cap))
                except (ArithmeticError,np.linalg.LinAlgError):
                    continue
        for f,c,o in initial:
            try:
                candidates.append(_fit(y,f,c,o,r,14))
            except (ArithmeticError,np.linalg.LinAlgError):
                continue
    return _choose(candidates,6)


def _scan(k,starts,tree,thin,r,y):
    if k>1:
        starts=[free._paraxial(f,c,o,r,tree,thin,11) for _,f,c,o in starts]
    pool=[]
    for _,f,c,o in sorted(starts,key=lambda a:a[0])[:2]:
        if f is None:
            continue
        # Linearized complex amplitudes have no physical ordering.
        for order in permutations(range(k)):
            x=free.design(k,f,c,order)
            h,u,b=free.refine(x,o,tree,thin,r,steps=15)
            if u is not None:
                pool.append((h,u,b))
    answers=[]
    for _,x,b in sorted(pool,key=lambda q:q[0])[:3]:
        d=free.evaluate(x,b,y,tree)
        if d is not None:
            answers.append(d)
    return min(answers,key=lambda q:q["score"]) if answers else None


def recover(points,eps,*,counts=(1,2,3),ridge=None):
    """Return one best trial per requested count. This is an unverified search."""
    y=np.unique(np.asarray(list(points),float),axis=0)
    counts=tuple(counts)
    if any(k not in (1,2,3) for k in counts):
        raise ValueError("expected 1, 2 or 3 wedges")
    if (len(y)<10 or not np.isfinite(float(eps)) or float(eps)<0
        or y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(y).all()):
        raise ValueError("expected ten or more finite planar positions and nonnegative tolerance")
    guide=y if ridge is None else np.unique(np.asarray(ridge,float),axis=0)
    if len(guide)<10 or guide.ndim!=2 or guide.shape[1]!=2 or not np.isfinite(guide).all():
        guide=y
    profiles=_profiles(guide) if set(counts)-{1} else []
    tree=cKDTree(y)
    thin=lm.zz(lm.sample(y,680))
    r=.5*np.ptp(y,axis=0).max()
    result={}
    prior=_seeds(profiles,2,r) if set(counts)-{1} else None
    for k in counts:
        starts=[(0,*lm.circle(guide))] if k==1 else prior if k==2 else _seeds(profiles,k,r,prior=prior)
        d=_scan(k,starts,tree,thin,r,y)
        if d is not None:
            result[k]=d
    return result
