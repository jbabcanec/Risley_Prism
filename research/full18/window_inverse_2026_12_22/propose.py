"""Continuous signed advances and unknown progression from unordered screen points.

Heuristic discovery only. The proof is always checked over the full finite
window against all unmodified points by verify.py.
"""
from itertools import permutations
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from research.full18.realizability_2026_12_22.engine import fit as snell
from research.full18.realizability_2026_12_22.engine.problem import number
from . import verify

TAU=2*np.pi


def _xy(z):
    return np.column_stack((z.real,z.imag))


def _z(p):
    return p[:,0]+1j*p[:,1]


def _unit(v):
    return v/np.maximum(1.e-15,np.abs(v))


def _thread(p,*,ridge=False):
    """Join reciprocal local continuations first, tangent-compatible ends next."""
    n=len(p)
    z=_z(p)
    if n<4:
        return z
    nei=cKDTree(p).query(p,k=min(11,n))[1][:,1:]
    d=z[nei]-z[:,None]
    if ridge:
        # Principal axis from the doubled angles of the local displacements.
        local=d[:,:7]
        pca=(local**2).sum(axis=1)
        anis=abs(pca)/(abs(local)**2).sum(axis=1)
        axis=np.exp(.5j*np.angle(pca))
        proj=axis.conj()[:,None]*d
        score=abs(proj)+.3*abs(proj.imag)
        left=np.where(proj.real<0,score,np.inf).argmin(axis=1)
        right=np.where(proj.real>0,score,np.inf).argmin(axis=1)
        chosen=nei[np.arange(n)[:,None],np.column_stack((left,right))]
        chosen[(anis<.85)|(proj.real.min(axis=1)>=0)|(proj.real.max(axis=1)<=0)]=-1
    else:
        a,b=np.triu_indices(nei.shape[1],1)
        err=np.abs(d[:,a]+d[:,b])+.18*(np.abs(d[:,a])+np.abs(d[:,b]))
        best=err.argmin(axis=1)
        chosen=nei[np.arange(n)[:,None],np.column_stack((a[best],b[best]))]
    adj=[[] for _ in range(n)]
    for i,(j,k) in enumerate(chosen.tolist()):
        for m in (j,k):
            if i<m and (chosen[m,0]==i or chosen[m,1]==i):
                adj[i].append(m)
                adj[m].append(i)
    seen=set()
    chunks=[]
    for start in sorted(range(n),key=lambda j:len(adj[j])):
        if start in seen:
            continue
        i=start
        strand=[]
        while i is not None:
            strand.append(i)
            seen.add(i)
            i=next((j for j in adj[i] if j not in seen),None)
        if len(strand)>=(6 if ridge else 3):
            chunks.append(strand)
    if not chunks:
        return z
    if len(chunks)>256:
        chunks=sorted(chunks,key=len,reverse=True)[:256]
    # Every fragment has two directed ends. A merge consumes exactly one
    # available end on each fragment. Prevent cycles until there is one path.
    ends=np.asarray([[s[0],s[-1]] for s in chunks]).ravel()
    def tangent(s):
        points=z[s[:11]]
        n=len(points)
        return (np.arange(n)[::-1]-(n-1)/2)@points*12/(n*n-1)
    if ridge:
        v=np.array([tangent(order) for s in chunks for order in (s,s[::-1])])
    else:
        prev=np.asarray([[s[1],s[-2]] for s in chunks]).ravel()
        v=z[ends]-z[prev]
    a,b=np.triu_indices(len(ends),1)
    d=z[ends[b]]-z[ends[a]]
    u=_unit(v)
    if ridge:
        # Cubic Hermite bending energy with regularization at short joins.
        du,dv=u[a],-u[b]
        W=np.sqrt(abs(v[a])*abs(v[b]))
        acc=3*abs(2*_unit(d)-du-dv)**2+abs(du-dv)**2
        score=abs(d)+acc*W**2/(abs(d)+W)
    else:
        penalty=2-((_unit(d)).conj()*(u[a]-u[b])).real
        score=abs(d)*(1+penalty)+np.maximum(abs(v[a]),abs(v[b]))*penalty
    free=set(range(len(ends)))
    parent=list(range(len(chunks)))
    def root(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    links={}
    for j in np.argsort(score):
        i,k=a[j],b[j]
        if i not in free or k not in free:
            continue
        m,l=root(i//2),root(k//2)
        if m==l:
            continue
        parent[m]=l
        links[i],links[k]=k,i
        free.remove(i)
        free.remove(k)
    path=[]
    i=min(free)
    while i is not None:
        s=chunks[i//2]
        path.extend(s if i%2==0 else s[::-1])
        i=links.get(i^1)
    return z[path]


def _parameters(z,limit=300):
    """Alternative phase gauges. None assumes known exposure times."""
    total=np.r_[0,np.cumsum(abs(np.diff(z)))]
    arc=total/total[-1]
    n=min(limit,len(z))
    s=np.linspace(0,1,n)
    sampled=np.interp(s,arc,z)
    # Curvature-weighted arclength starts near equi-affine progression.
    a=gaussian_filter1d(sampled,1.1,mode='nearest')
    turn=np.abs(np.angle(np.diff(a)[1:]*np.diff(a)[:-1].conj()))
    w=np.pad(turn,(1,1),mode='edge')
    w=np.maximum(w,np.mean(w)*.05+1.e-10)**(1/3)
    alt=np.cumsum(np.r_[0,w[1:]+w[:-1]])
    yield sampled,alt/alt[-1]
    yield z[np.rint(s*(len(z)-1)).astype(int)],s
    yield sampled,s


def _basis(t,f):
    return np.exp(1j*TAU*(t[:,None]-.5)*f[None,:])


def _vp(y,t,f,iterations=10):
    """Real-frequency variable projection with free complex amplitudes."""
    best=(np.inf,)
    for _ in range(iterations):
        B=_basis(t,f)
        M=np.column_stack((np.ones(len(t)),B))
        c=np.linalg.lstsq(M,y,rcond=1.e-7)[0]
        d=M@c-y
        score=np.linalg.norm(d)
        if score<best[0]:
            best=score,f,c,d
        J=1j*TAU*(t[:,None]-.5)*B*c[None,1:]
        J-=M@np.linalg.lstsq(M,J,rcond=1.e-7)[0]
        norm=np.linalg.norm(J,axis=0)
        h=np.linalg.solve((J.conj().T@J).real+np.diag(.002*norm**2+1.e-12),
                          (J.conj().T@d).real)
        if np.linalg.norm(h)<1.e-6:
            break
        f=f-np.clip(h,-.18,.18)
    return best


def _tones(y,t,cap,width):
    """Forward selection in an orthogonalized continuous Fourier dictionary."""
    grid=np.arange(1,4*cap+1)*.25
    grid=np.r_[-grid[::-1],grid]
    D=_basis(t,grid)
    current=[(np.linalg.norm(y-y.mean()),np.empty(0),np.array([y.mean()]),y-y.mean())]
    for k in range(1,4):
        pool=[]
        for _,f,c,resid in current:
            M=np.column_stack((np.ones(len(t)),_basis(t,f)))
            U=np.linalg.qr(M,mode='reduced')[0]
            den=np.sqrt(np.maximum(len(t)-np.sum(abs(U.conj().T@D)**2,axis=0),1.e-7))
            merit=abs(resid.conj()@D)/den
            for _ in range(width):
                j=merit.argmax()
                if merit[j]<=1.e-12:
                    break
                cand=np.r_[f,grid[j]]
                merit[abs(grid-grid[j])<.65]=-np.inf
                ans=_vp(y,t,cand)
                if np.max(abs(ans[2][1:]))<4*np.max(abs(y-y.mean())):
                    pool.append(ans)
        current=[]
        for result in sorted(pool,key=lambda r:r[0]):
            if any(np.max(abs(np.sort(q[1])-np.sort(result[1])))<.1 for q in current):
                continue
            current.append(result)
            if len(current)==width:
                break
        yield current


def _linear(d,J,v,drag,leading,trust=None):
    """Eliminate local scalar progress, then profile the leading columns."""
    u=_unit(v)
    rot=1j*u
    axes=np.r_[rot,u]
    w=np.ones(2*len(v))
    w[len(v):]=drag
    w[[0,len(v)-1,len(v),-1]]=np.sqrt(len(v)/30.)
    A=(np.vstack((J,J))*axes.conj()[:,None]).real*w[:,None]
    r=(np.r_[d,d]*axes.conj()).real*w
    scale=np.linalg.norm(A,axis=0)+1.e-10
    penalty=np.full(len(scale),.012)
    if trust is not None:
        penalty[2:]+=.15*np.linalg.norm(r)/(scale[2:]*trust)
    A=np.vstack((A/scale,np.diag(penalty)))
    r=np.r_[r,np.zeros(len(scale))]
    # Block elimination keeps d, g, bx, by and the two registration offsets
    # in the conditional least squares solve rather than the nonlinear block.
    U,R=np.linalg.qr(A[:,:leading],mode='reduced')
    C=A[:,leading:]
    h=np.linalg.lstsq(C-U@(U.T@C),r-U@(U.T@r),rcond=None)[0]
    h=np.r_[np.linalg.solve(R,U.T@(r-C@h)),h]/scale
    dt=((d-J@h)*u.conj()).real/np.maximum(abs(v),1.e-10)
    dt[:1]=dt[-1:]=0
    return h,dt*(1-drag**2)


def _step(t,h):
    a=t-np.clip(h,-.035,.035)
    return .5*(np.maximum.accumulate(a)+np.minimum.accumulate(a[::-1])[::-1]).clip(0,2)


def _warp(y,t,f,c,steps=14):
    best=(np.inf,)
    k=len(f)
    for j in range(steps):
        B=_basis(t,f)
        z=c[0]+B@c[1:]
        v=B@(1j*TAU*f*c[1:])
        d=z-y
        score=np.linalg.norm(d)/np.sqrt(len(y))
        if score<best[0]:
            best=score,f,c,t
        F=1j*TAU*(t[:,None]-.5)*B*c[None,1:]
        J=np.column_stack((np.ones(len(t)),np.full(len(t),1j),B,1j*B,F))
        h,dt=_linear(d,J,v,max(.002,.15*.65**j),2+2*k)
        a=max(1.,np.max(abs(h[-k:]))/.16)
        f=f-h[-k:]/a
        c=c-np.r_[h[0]+1j*h[1],h[2:2+k]+1j*h[2+k:2+2*k]]/a
        t=_step(t,dt/a)
    return best


def _single(y):
    """A single complex exponential covers an arc, including repeated turns."""
    q=y-y.mean(axis=0)
    b=np.column_stack((2*q,np.ones(len(y))))
    center=np.linalg.lstsq(b,np.sum(q*q,axis=1),rcond=None)[0][:2]+y.mean(axis=0)
    p=_z(y-center)
    angles=np.angle(p)
    ordered=np.argsort(angles)
    i=np.argmax(np.diff(np.r_[angles[ordered],angles[ordered[0]]+TAU]))
    path=np.roll(ordered,-i-1)
    a=np.unwrap(angles[path])
    f=np.array([(a[-1]-a[0])/TAU])
    if f[0]<1.e-6:
        return
    c=np.array([complex(*center),np.median(abs(p))*np.exp(.5j*(a[-1]+a[0]))])
    keep=np.linspace(0,len(a)-1,min(300,len(a))).astype(int)
    t=(a[keep]-a[0])/(a[-1]-a[0])
    z=_z(y)[path[keep]]
    yield np.linalg.norm(c[0]+_basis(t,f)@c[1:]-z)/np.sqrt(len(z)),z,t,f,c


def _seeds(p,cap,width):
    yield 1,list(_single(p))
    path=_thread(p)
    paths=[path]
    if len(path)<.95*len(p) or np.median(abs(np.diff(path,2)))>.1*np.median(abs(np.diff(path))):
        paths.insert(0,_thread(p,ridge=True))
    gauges=[(y,_tones(y,t,cap,width),t) for path in paths if len(path)>=4 for y,t in _parameters(path)]
    for k in range(1,4):
        pool=[]
        for y,seq,t in gauges:
            for _,f,c,_ in next(seq):
                err,u,a,s=_warp(y,t,f,c)
                if np.isfinite(err):
                    pool.append((err,y,s,u,a))
        keep=[]
        for candidate in sorted(pool,key=lambda s:s[0]):
            f=candidate[3]
            if any(min(np.max(abs(np.sort(f)-np.sort(q[3]*sign))) for sign in (-1,1))<.003
                   for q in keep):
                continue
            keep.append(candidate)
            if len(keep)>=width:
                break
        yield k,keep


def _layout(f,c,order):
    k=len(f)
    x=np.zeros(18)
    order=list(order)
    x[:k]=f[order]
    a=c[1:][order]
    x[6:6+k]=(np.angle(a)/TAU-.5*x[:k]+.5)%1-.5
    x[9:12]=1.
    x[9:9+k]=1.5
    x[12]=np.clip(max(abs(a))/.07,90,200)
    x[13]=9.
    lever=x[12]+x[13]*(2-np.arange(k))+np.asarray([sum(3/x[10+i:12]) for i in range(k)])
    x[3:3+k]=np.clip(abs(a)/(.5*lever),1.e-7,.32)
    return x


def _fit(y,t,x,k,eps,steps=14):
    """Full coupled model. The computational time unit is the whole window."""
    ids=[12,13,16,17]+[j+i for j in (0,3,6,9) for i in range(k)]+[14,15]
    trust=np.array([20.,3.,.8,.8]+[.18]*k+[.05]*k+[.085]*k+[.05]*k+[.009]*2)
    state=(np.inf,None,None)
    offset=None
    for i in range(steps):
        out,valid,der,*_=snell._rays(x,t,True)
        if not valid.all():
            break
        z=_z(out)
        if offset is None:
            offset=(y-z).mean()
        d=z+offset-y
        score=np.linalg.norm(d)/np.sqrt(len(d))+.25*max(abs(d))
        if not np.isfinite(score):
            break
        if score<state[0]:
            state=score,x,offset
        if max(abs(d))<.1*eps:
            break
        J=der[:,0]+1j*der[:,1]
        velocity=J[:,6:9]@x[:3]
        J=J[:,ids]
        center=J.mean(axis=0)
        A=np.column_stack((np.ones(len(y)),np.full(len(y),1j),J-center))
        h,dt=_linear(d,A,velocity,max(.0001,.025*.60**i),6,trust)
        a=max(1.,np.max(abs(h[2:])/trust))
        u=x.copy()
        u[ids]-=h[2:]/a
        u[3:3+k]=np.clip(u[3:3+k],1.e-7,.324)
        u[9:9+k]=np.clip(u[9:9+k],1.001,1.55)
        u[12:]=np.clip(u[12:],[20,.5,-.034,-.034,-5,-5],[200,15,.034,.034,5,5])
        offset-=complex(*h[:2])/a + center@(u[ids]-x[ids])
        u[6:9]=(u[6:9]+.5)%1-.5
        t=_step(t,dt/a)
        x=u
    return state


def _score(x,b,p,tree,eps):
    # These floating point distances only prioritize the independent proofs.
    n=max(1024,min(32768,6*len(p)))
    y=snell.forward(x,np.linspace(0,1,n))+b
    if not np.isfinite(y).all():
        return np.inf,x
    forward=tree.query(y)[0]
    reverse=cKDTree(y).query(p)[0]
    score=max(forward.max(),reverse.max())
    best=score,x
    if score<.8*eps or np.quantile(forward,.85)>1.1*eps:
        return best
    # For fixed rates a different subinterval has the same hardware.
    # Find connected runs satisfying the forward test, and check each
    # against all points to avoid rewarding an incomplete scan.
    t=np.linspace(-.25,1.25,3*n//2+1)
    y=snell.forward(x,t)+b
    keep=np.isfinite(y).all(axis=1)
    error=np.full(len(t),np.inf)
    error[keep]=tree.query(y[keep])[0]
    for cutoff in (.70,.95,1.15):
        run=np.r_[False,error<=cutoff*eps,False]
        edges=np.where(run[:-1]!=run[1:])[0].reshape(-1,2)
        for i,j in edges:
            if j-i<n//3:
                continue
            dist,closest=cKDTree(y[i:j]).query(p)
            lo,hi=i+closest.min(),i+closest.max()
            sc=max(dist.max(),error[lo:hi+1].max())
            if sc<best[0]:
                proposal=x.copy()
                proposal[6:9]=(x[6:9]+x[:3]*t[lo]+.5)%1-.5
                proposal[:3]*=t[hi]-t[lo]
                best=sc,proposal
    return best


def _proof(points,eps,x,b):
    duration=max(1,int(np.ceil(max(abs(x[:3]))/3.5)))
    v=list(map(number,x))
    v[:3]=[a/duration for a in v[:3]]
    shift=list(map(number,b))
    local=[(a-shift[0],b-shift[1]) for a,b in points]
    proof=verify.certify(local,eps,v,duration)
    if not proof:
        return None
    return dict(status="FEASIBLE",count=sum(v[3+i]>0 and v[9+i]>1 for i in range(3)),
                duration_s=str(duration),settings=list(map(str,v)),
                translation_mm=list(map(str,shift)),upper_mm=proof["upper_mm"],proof=proof)


def check(points,eps,design):
    """Recreate the ordered hardware and check against the complete input set."""
    try:
        shift=list(map(number,design["translation_mm"]))
        x=list(map(number,design["settings"]))
        if len(shift)!=2 or len(x)!=18:
            return False
        cloud=[(number(a)-shift[0],number(b)-shift[1]) for a,b in points]
        count=sum(x[3+i]>0 and x[9+i]>1 for i in range(3))
        return (design["status"]=="FEASIBLE" and type(design["count"])==int
                and 1<=count==design["count"]<=3 and design["upper_mm"]==design["proof"]["upper_mm"]
                and verify.verify(cloud,eps,x,design["duration_s"],design["proof"]))
    except (TypeError,ValueError,KeyError,ArithmeticError,IndexError):
        return False


def recover(points,eps,*,cap=8,width=2):
    """Find a checked working scanner, without a supplied count or time data.

    points are unordered screen coordinates in mm. eps is the allowed
    symmetric Euclidean Hausdorff distance in mm. cap sets the search range
    of the coarse spectral dictionary. Refinement is continuous. Failure of
    the search carries no exclusion or minimum-count claim.
    """
    q=sorted(set((number(a),number(b)) for a,b in points))
    e=number(eps)
    if not q or e<0 or type(cap)!=int or cap<=0 or type(width)!=int or width<=0:
        raise ValueError("expected points, nonnegative eps and positive integer cap and width")
    if len(q)<4 or e==0:
        return dict(status="UNKNOWN")
    origin=q[len(q)//2]
    p=np.asarray([(a-origin[0],b-origin[1]) for a,b in q],float)
    tree=cKDTree(p)
    radius=np.linalg.norm(p-p.mean(axis=0),axis=1).max()
    for k,seeds in _seeds(p,cap,width):
        for score,y,t,f,c in seeds:
            if score>max(.22*radius,2*float(e)):
                continue
            pool=[]
            for order in permutations(range(k)):
                x=_layout(f,c,order)
                _,u,o=_fit(y,t,x,k,float(e))
                if u is None:
                    continue
                b=np.array([o.real,o.imag])
                merit,u=_score(u,b,p,tree,float(e))
                if merit<1.25*float(e):
                    pool.append((merit,u,b))
                if merit<=.8*float(e):
                    break
            for _,u,b in sorted(pool,key=lambda r:r[0]):
                z=[number(i)+j for i,j in zip(b,origin)]
                d=_proof(q,e,u,z)
                if d is not None:
                    if not check(q,e,d):
                        raise ArithmeticError("independent replay failed")
                    return d
    return dict(status="UNKNOWN")


if __name__=="__main__":
    from pathlib import Path
    import argparse
    from research.full18.realizability_2026_12_22.engine.problem import read_json
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points",type=Path)
    ap.add_argument("--eps",required=True)
    ap.add_argument("--cap",type=int,default=8)
    ap.add_argument("--width",type=int,default=2)
    a=ap.parse_args()
    print(json.dumps(recover(read_json(a.points,decimal=True),a.eps,cap=a.cap,width=a.width),indent=2))

