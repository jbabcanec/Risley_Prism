"""Discovery from unlabelled planar sets through the support of a full orbit.

No ordering, phase tagging, time estimates or alignment labels are used.
Only the candidate *forward* model samples the unit circle. Numerical search
is heuristic. An independent interval checker must verify each accepted fit.
"""
from functools import lru_cache
from itertools import permutations
from math import gcd
import numpy as np
from scipy.spatial import cKDTree
from research.full18.blind_shape_2026_12_22 import propose as old
from research.full18.realizability_2026_12_22.engine import fit as snell

TAU=2*np.pi
_xy=old._xy
_z=old._complex


def _centers(y):
    """Alternates near the center of the outline and of its visible length."""
    mid=(y.max(axis=0)+y.min(axis=0))/2
    size=np.linalg.norm(y-mid,axis=1).max()
    # Directionally averaged support (Steiner point) commutes with translations.
    t=np.arange(96)*TAU/96
    unit=np.stack((np.cos(t),np.sin(t)),axis=0)
    h=np.max((y-mid)@unit,axis=0)
    steiner=mid+2*np.mean(unit*h,axis=1)
    centers=[steiner]
    for cen in (mid,y.mean(axis=0)):
        if all(np.linalg.norm(cen-c)>.012*size for c in centers):
            centers.append(cen)
    return centers


def _circle(y):
    a=y-y.mean(axis=0)
    sol=np.linalg.lstsq(np.column_stack((2*a,np.ones(len(a)))),(a*a).sum(axis=1),rcond=None)[0]
    center=y.mean(axis=0)+sol[:2]
    r=np.linalg.norm(y-center,axis=1)
    return center,.5*(r.max()+r.min())


def _h(n):
    d=np.array([n[1]-n[2],n[2]-n[0],n[0]-n[1]])
    return d//gcd(*d.tolist())


@lru_cache(maxsize=4096)
def _support(h_tuple,detail):
    """Coarse chart at an exposed point. See shape.md for its bound."""
    h=np.asarray(h_tuple)
    d=detail
    ix=np.array([(i,j,d-i-j) for i in range(1,d) for j in range(1,d-i)])
    a=ix/d
    # Include a thin boundary layer toward zero amplitude.
    extra=np.eye(3)[None,:,:]+np.zeros((d-1,1,1))
    for i in range(3):
        extra[:,i,i]=.035
        extra[:,i,(i+1)%3]=.965*np.arange(1,d)/d
        extra[:,i,(i+2)%3]=.965-extra[:,i,(i+1)%3]
    a=np.vstack((a,extra.reshape(-1,3)))
    beta_max=np.pi/np.sum(np.abs(h)**(4/3))**1.5
    # Truncate each positive-real slice at its own phase-compatibility limit.
    left=np.zeros(len(a))
    right=np.full(len(a),beta_max)
    for _ in range(12):
        mid=(left+right)*.5
        inside=np.sum(np.arctan(mid[:,None]*h/a)*h,axis=1)<=np.pi
        left=np.where(inside,mid,left)
        right=np.where(inside,right,mid)
    steps=max(2,min(10,int(np.ceil(2.7*detail*beta_max*max(abs(h))))))
    beta=np.linspace(-1,1,steps*2+1)[:,None]*left
    c=a+1j*beta[:,:,None]*h
    return c.reshape(-1,3)


@lru_cache(maxsize=128)
def _basis(n,size):
    return old._basis(n,size)


def _pool(y,k,cap,detail):
    pool=[]
    centers=_centers(y)
    if k==1:
        center,r=_circle(y)
        return [(0.,(1,),np.array([complex(r)]),complex(*center))]
    families=list(old._families(k,cap))
    for center in centers:
        cloud=y-center
        z=_z(cloud)
        r=abs(z).max()
        outer=old._outer(z)
        if abs(outer)<.5*r or abs(outer)>1.1*r:
            outer=z[abs(z).argmax()]
        rmin=abs(z).min()
        box,n=old._raster(cloud,r)
        def rank(nturns,co,count):
            u=co@_basis(nturns,count).T
            a=np.rint(u.real*((n-2)/r)).astype(np.int32)+n
            b=np.rint(u.imag*((n-2)/r)).astype(np.int32)+n
            d=box[a.clip(0,2*n),b.clip(0,2*n)]
            # Include a rough exterior charge for clipping an oversized curve.
            s=np.mean(d*d,axis=1)+.14*np.max(d,axis=1)**2
            norm2=u.real*u.real+u.imag*u.imag
            s+=.5*np.maximum(np.sqrt(norm2.max(axis=1))-r,0.)**2
            s+=.16*(np.sqrt(norm2.min(axis=1))-rmin)**2
            return s
        for turns in families:
            if k==2:
                a=abs(outer)
                ratio=min(.995,rmin/a)
                w=np.array([(1+ratio)*.5,(1-ratio)*.5,.5,.35,.65])
                co=outer*np.column_stack((w,1-w))
                scores=rank(turns,co,247)
                top=np.argsort(scores)[:2]
            else:
                co=outer*_support(tuple(_h(turns)),detail)
                scores=rank(turns,co,157)
                top=np.argpartition(scores,3)[:3]
            for i in top:
                pool.append((scores[i],turns,co[i].copy(),complex(*center)))
    pool.sort(key=lambda v:v[0])
    return pool


def _spread(y,size):
    """Uniform subset for search only. All inputs return in final scoring."""
    if len(y)<=size:
        return y
    scale=np.max(np.ptp(y,axis=0))
    lo,hi=4.,1024.
    best=y
    for _ in range(8):
        f=(lo*hi)**.5
        cells=np.rint((y-y.min(axis=0))*(f/scale)).astype(np.int64)
        code=cells[:,0]+2048*cells[:,1]
        _,ix=np.unique(code,return_index=True)
        if len(ix)<=size:
            lo=f
            best=y[ix]
        else:
            hi=f
    return best


def _nearest(z,tangent,thin):
    """Nearest of the two polyline edges adjoining the closest sample."""
    dist,idx=cKDTree(_xy(z)).query(_xy(thin))
    a=np.stack((idx-1,idx))
    b=(a+1)%len(z)
    step=z[b]-z[a]
    f=(((thin-z[a])*step.conj()).real/np.maximum(1e-30,abs(step)**2)).clip(0,1)
    delta=z[a]+f*step-thin
    col=np.arange(len(thin))
    row=np.argmin(abs(delta),axis=0)
    i,j,u=a[row,col],b[row,col],f[row,col]
    return i,j,u,delta[row,col],tangent[i]*(1-u)+tangent[j]*u


def _rows(z,tangent,J,thin,fulltree):
    """Both directions use the displacement normal to the candidate."""
    i,j,u,rev,w=_nearest(z,tangent,thin)
    dist,idx=fulltree.query(_xy(z))
    delta=np.concatenate((z-_z(fulltree.data[idx]),rev))
    v=np.r_[tangent,w]
    p=1j*v/np.maximum(abs(v),1.e-14)
    # If the nearest point is a cusp, tangent projection is unreliable.
    # Use the full displacement direction in that row.
    ratio=abs((p.conj()*delta).real)/np.maximum(abs(delta),1.e-14)
    use=(abs(v)<1.e-8*abs(v).max())|((ratio<.25)&(abs(delta)>.04*np.ptp(z.real)))
    p[use]=delta[use]/np.maximum(abs(delta[use]),1.e-14)
    D=np.vstack((J,J[i]+u[:,None]*(J[j]-J[i])))
    return (p.conj()[:,None]*D).real,(p.conj()*delta).real,abs(delta)


def _key(d):
    return np.sqrt(np.mean(d*d))+.4*d.max()


def _ls(A,d,w,trust):
    weight=np.sqrt(w/np.mean(w))
    A=A*weight[:,None]
    d=d*weight
    penalty=np.linalg.norm(d)/np.maximum(trust,1.e-12)
    norm=np.linalg.norm(A,axis=0)
    scale=np.maximum(norm,penalty)+1.e-12
    A=A/scale
    t=np.linalg.solve(A.T@A+np.diag((penalty/scale)**2+.0005),A.T@d)/scale
    return t/max(1.,np.max(abs(t)/trust))


def _coarse(turns,c,center,thin,tree,r):
    k=len(turns)
    B=_basis(turns,503)
    D=np.column_stack((np.ones(len(B)),B))
    J=np.column_stack((D,1j*D))
    best=(np.inf,c,center)
    v=np.r_[center,c]
    trust=np.full(2*(k+1),.2*r)
    for _ in range(12):
        z=D@v
        tangent=B@(1j*np.asarray(turns)*v[1:])
        A,d,dabs=_rows(z,tangent,J,thin,tree)
        score=_key(dabs)
        if score<best[0]:
            best=score,v[1:],v[0]
        h=_ls(A,d,np.ones(len(d)),trust)
        v=v-(h[:k+1]+1j*h[k+1:])
        if np.linalg.norm(h)<r*1.e-5:
            break
    return best

def _physical(x,shift,k,tree,thin,r,steps,hard=False):
    ids=[12,13,16,17]+[j+i for j in (3,6,9) for i in range(k)]+[14,15]
    trust=np.array([.1*r,.1*r,20.,3.,1.,1.]+[.05]*k+[.08]*k+[.05]*k+[.01,.01])
    lo=np.array([1.e-7]*k+[-.5]*k+[1.001]*k+[20.,.5,-.034,-.034,-5.,-5.])
    hi=np.array([.324]*k+[.5]*k+[1.55]*k+[200.,15.,.034,.034,5.,5.])
    allopt=[j+i for j in (3,6,9) for i in range(k)]+list(range(12,18))
    n=max(821,int(max(abs(x[:3]))*156))
    if hard:
        n*=2
    t=np.arange(n)/n
    best=(np.inf,x,shift)
    for it in range(steps):
        pos,valid,J,*_=snell._rays(x,t,True)
        if not valid.all():
            break
        z=_z(pos)+shift
        tangent=_z(J[:,:,6:9]@x[:3])
        deriv=J[:,0,ids]+1j*J[:,1,ids]
        # Keep registration separate from the average response of the optics.
        dc=deriv.mean(axis=0)
        D=np.column_stack((np.ones(n),np.full(n,1j),deriv-dc))
        A,d,dabs=_rows(z,tangent,D,thin,tree)
        score=(_key(dabs) if not hard else dabs.max()+.08*np.sqrt(np.mean(dabs*dabs)))
        if score<best[0]:
            best=score,x,shift
        w=np.ones(len(d))
        if hard:
            # Active constraints in each direction receive large weights.
            # Repeated solve on a smoothed p-norm, never a proof.
            gamma=2+min(10,it)
            w=.002+(dabs/max(1.e-12,dabs.max()))**gamma
        else:
            w[n:]=n/len(thin)
        h=_ls(A,d,w,trust)
        u=x.copy()
        u[ids]-=h[2:]
        u[6:6+k]=(u[6:6+k]+.5)%1-.5
        u[allopt]=np.clip(u[allopt],lo,hi)
        change=(u[ids]-x[ids])
        change[4+k:4+2*k]=(change[4+k:4+2*k]+.5)%1-.5
        offset=shift-complex(*h[:2])-dc@change
        x,shift=u,offset
        if np.linalg.norm(A@h)<.00001*r*np.sqrt(len(d)):
            break
    return best


def _evaluate(x,shift,y,tree):
    # Dense phase grid for a numerical screening statistic. No certification.
    n=max(8192,int(max(abs(x[:3]))*2600))
    z=snell.forward(x,np.arange(n)/n)+_xy(np.array([shift]))[0]
    if not np.isfinite(z).all():
        return None
    forward=tree.query(z)[0]
    reverse=cKDTree(z).query(y)[0]
    return dict(x=x.tolist(),shift=[float(shift.real),float(shift.imag)],
                score=float(max(forward.max(),reverse.max())),
                trajectory_to_target=float(forward.max()),
                target_to_trajectory=float(reverse.max()),
                trajectory_rms=float(np.sqrt(np.mean(forward**2))),
                target_rms=float(np.sqrt(np.mean(reverse**2))),samples=n)


def _models(y,k,tree,thin,cap,width,detail):
    r=np.max(np.ptp(y,axis=0))*.5
    pool=_pool(y,k,cap,detail)
    probes=thin[::max(1,len(thin)//160)]
    ranked=[]
    for _,turns,c,center in pool[:max(160,32*width)]:
        z=center+_basis(turns,607)@c
        forward=tree.query(_xy(z))[0]
        reverse=cKDTree(_xy(z)).query(probes)[0]
        score=_key(forward)+_key(reverse)
        ranked.append((score,turns,c,center))
    ranked.sort(key=lambda v:v[0])
    refined=[]
    seen={}
    for _,turns,c,center in ranked:
        if seen.get(turns,0)>=3:
            continue
        seen[turns]=seen.get(turns,0)+1
        score,a,b=_coarse(turns,c,center,_z(thin),tree,r)
        refined.append((score,turns,a,b))
        if len(refined)>=max(12,4*width):
            break
    refined.sort(key=lambda v:v[0])
    kept=[]
    for score,turns,c,center in refined:
        if any(n==turns and max(abs(abs(b)-abs(c)))<.006*r for n,b in kept):
            continue
        kept.append((turns,c))
        for order in permutations(range(k)):
            screen=float(np.clip(max(abs(c))/.06,90,200))
            x=old._layout(turns,c,order,screen=screen,gap=9.)
            x[:3]*=old.PERIOD
            yield x,center
        if len(kept)>=width:
            break


def recover(points,eps,*,cap=12,counts=(1,2,3),width=3,detail=7):
    """Best prompt-free full-cycle proposal per requested active count.

    x[:3] are signed total turns, so evaluate with snell.forward(x,[0..1]).
    To realize this path use duration T >= max(abs(turns))/3.5, replacing
    those three coordinates by turns/T. The shift maps to the input frame.
    Scores are sampled symmetric Hausdorff estimates in input units.
    """
    y=np.unique(np.asarray(list(points),float),axis=0)
    counts=tuple(counts)
    if (y.ndim!=2 or y.shape[1]!=2 or len(y)<3 or not np.isfinite(y).all()
        or not np.isfinite(float(eps)) or float(eps)<0):
        raise ValueError("expected at least three distinct finite points and nonnegative tolerance")
    if any(k not in (1,2,3) for k in counts) or cap<2 or width<1 or detail<4:
        raise ValueError("use 1 to 3 active, cap >= 2, width >= 1, detail >= 4")
    r=.5*np.max(np.ptp(y,axis=0))
    thin=_spread(y,880)
    tree=cKDTree(y)
    result={}
    for k in counts:
        finalists=[]
        for x,s in _models(y,k,tree,thin,cap,width,detail):
            trial=_physical(x,s,k,tree,_z(thin),r,8)
            if np.isfinite(trial[0]):
                finalists.append(trial)
        finalists.sort(key=lambda v:v[0])
        candidate=[]
        for _,x,s in finalists[:width]:
            initial=_evaluate(x,s,y,tree)
            if initial:
                candidate.append(initial)
            _,u,b=_physical(x,s,k,tree,_z(y),r,10,hard=True)
            end=_evaluate(u,b,y,tree)
            if end:
                candidate.append(end)
        if candidate:
            result[k]=min(candidate,key=lambda d:d["score"])
    return result
