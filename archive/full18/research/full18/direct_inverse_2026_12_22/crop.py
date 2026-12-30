"""Partial trajectories from the geometric support of longer trial orbits.

Estimate a parent curve, then cut out an unoccupied parameter interval.
This is a proposal. No winding or periodic closure enters any exclusion.
"""
import numpy as np
from scipy.spatial import cKDTree
from itertools import permutations
from research.full18.geometric_inverse_2026_12_22 import shape,free
from research.full18.geometric_inverse_2026_12_22.landmarks import snell,xy,zz


def _robust(x,shift,k,tree,obs,r,steps):
    # All observation residuals participate. Only the candidate-to-mark
    # discrepancy is redescending, so missing arcs cannot bias the fit.
    idx=[12,13,16,17]+[j+i for j in (3,6,9) for i in range(k)]+[14,15]
    trust=np.array([.08*r,.08*r,20,3,1,1]+[.035]*k+[.05]*k+[.04]*k+[.009,.009])
    n=max(1200,int(max(abs(x[:3]))*256))
    t=np.arange(n)/n
    best=(np.inf,None,None)
    for _ in range(steps):
        pos,ok,J,*_=snell._rays(x,t,True)
        if not ok.all():
            break
        z=zz(pos)+shift
        vel=zz(J[:,:,6:9]@x[:3])
        a=J[:,0,idx]+1j*J[:,1,idx]
        dc=a.mean(axis=0)
        D=np.column_stack((np.ones(n),np.full(n,1j),a-dc))
        A,d,mag=shape._rows(z,vel,D,obs,tree)
        fw,rv=mag[:n],mag[n:]
        q=max(.0004*r,2*np.quantile(fw,.65))
        w=np.r_[.4/(1+(fw/q)**4),np.full(len(obs),n/len(obs))]
        score=np.sqrt(np.mean(rv**2))+.1*rv.max()+.2*np.quantile(fw,.65)
        if score<best[0]:
            best=score,x,shift
        h=shape._ls(A,d,w,trust)
        u=x.copy()
        u[idx]-=h[2:]
        u[3:3+k]=np.clip(u[3:3+k],1.e-7,.324)
        u[9:9+k]=np.clip(u[9:9+k],1.001,1.55)
        u[12:]=np.clip(u[12:],[20,.5,-.034,-.034,-5,-5],[200,15,.034,.034,5,5])
        shift-=complex(*h[:2])+dc@(u[idx]-x[idx])
        u[6:9]=(u[6:9]+.5)%1-.5
        x=u
    return best


def _cut(x,shift,y):
    """Find the longest missing interval in the intrinsic length of the model."""
    n=max(8192,int(max(abs(x[:3]))*3000))
    z=zz(snell.forward(x,np.arange(n)/n))+shift
    a,b,t,_,_=shape._nearest(z,z,zz(y))
    u=np.sort((a+t)%n)
    s=np.r_[0.,abs(np.diff(np.r_[z,z[0]])).cumsum()]
    m=np.interp(u,np.arange(n+1),s)
    gap=np.diff(np.r_[m,m[0]+s[-1]])
    j=gap.argmax()
    start=u[(j+1)%len(u)]/n
    duration=(u[j]/n-start)%1.
    out=x.copy()
    out[6:9]=(x[6:9]+start*x[:3]+.5)%1-.5
    out[:3]*=duration
    return out


def _pool(y,k,tree,cap,width):
    """Multiple angular charts using a bounded influence distance field."""
    if k==1:
        yield from shape._models(y,k,tree,shape._spread(y,900),cap,width,7)
        return
    front=[]
    probing=shape._spread(y,450)
    for center in shape._centers(y):
        pos=y-center
        z=zz(pos)
        r=abs(z).max()
        u=shape.old._outer(z)
        if not .6*r<abs(u)<1.1*r:
            u=z[abs(z).argmax()]
        table,n=shape.old._raster(pos,r)
        scores=[]
        for f in shape.old._families(k,cap):
            if k==3:
                a=shape._support(tuple(shape._h(f)),6)
            else:
                w=np.arange(1,24)/24
                a=np.column_stack((w,1-w))
            basis=shape._basis(f,181)
            for scale in (1.,.92):
                c=a*(u*scale)
                test=c@basis.T
                x=np.rint((n-2)*test.real/r).astype(int)+n
                b=np.rint((n-2)*test.imag/r).astype(int)+n
                err=table[x.clip(0,2*n),b.clip(0,2*n)]
                w=np.mean(np.log1p((err/(.028*r))**2),axis=1)
                j=w.argmin()
                scores.append((w[j],f,c[j]))
        for _,f,c in sorted(scores,key=lambda a:a[0])[:180]:
            path=xy(shape._basis(f,1801)@c)+center
            d=tree.query(path)[0]
            b=cKDTree(path).query(probing)[0]
            score=np.mean(np.log1p((d/(.02*r))**2))+np.mean(np.log1p((b/(.02*r))**2))
            front.append((score,f,c,complex(*center)))
    top=[]
    for h,f,c,center in sorted(front,key=lambda a:a[0]):
        if any(g==f and max(abs(b-c))<.01*max(abs(c)) for g,b in top):
            continue
        top.append((f,c))
        for order in permutations(range(k)):
            x=free.design(k,np.asarray(f),c,order)
            yield x,center
        if len(top)>=width:
            break


def recover(points,eps,*,counts=(1,2,3),cap=12,width=5):
    y=np.unique(np.asarray(points,float),axis=0)
    tree=cKDTree(y)
    r=np.ptp(y,axis=0).max()/2
    if len(y)<10 or r<=0:
        return {}
    thin=shape._spread(y,1200)
    obs=zz(thin)
    result={}
    for k in counts:
        starts=[]
        for x,c in _pool(y,k,tree,cap,width):
            h,u,b=_robust(x,c,k,tree,obs,r,9)
            if u is not None:
                starts.append((h,u,b))
        candidates=[]
        for _,x,c in sorted(starts,key=lambda z:z[0])[:max(3,width)]:
            h,u,b=_robust(x,c,k,tree,zz(shape._spread(y,3000)),r,20)
            if u is not None:
                crop=_cut(u,b,y)
                variants=[(crop,b)]
                _,v,a=free.refine(crop,b,tree,obs,r,steps=18)
                if v is not None:
                    variants.append((v,a))
                for curve,center in variants:
                    d=free.evaluate(curve,center,y,tree)
                    if d is not None:
                        candidates.append(d)
        if candidates:
            result[k]=min(candidates,key=lambda q:q["score"])
    return result
