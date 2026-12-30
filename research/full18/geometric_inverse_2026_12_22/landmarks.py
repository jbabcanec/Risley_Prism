"""Open-window geometric seeds. No path ordering or clock on the observed samples.

Eliminate all phasor coefficients by two endpoint positions and directions.
A third component needs one more position. Optimize its unknown phase in
the dictionary along with all total signed advances. Only the endpoints
receive fixed roles. All later matching is by geometric distance.
"""
from itertools import combinations, permutations
from functools import lru_cache
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from research.full18.realizability_2026_12_22.engine import fit as snell

TAU=2*np.pi


def xy(z):
    return np.column_stack((z.real,z.imag))


def zz(y):
    return y[:,0]+1j*y[:,1]


def ends(y):
    """Local one-sided tangent evidence, without linking the points."""
    z=zz(y)
    if len(y)<10:
        return None
    tree=cKDTree(y)
    d,idx=tree.query(y,k=5)
    delta=z[idx[:,1:]]-z[:,None]
    t=np.exp(.5j*np.angle((delta**2).sum(axis=1)))
    t*=np.where((t.conj()*delta.mean(axis=1)).real>=0,1.,-1.)
    b=t.conj()[:,None]*delta
    h=np.maximum(d[:,-1],1.e-12)
    score=(b.real.min(axis=1)-np.sqrt((b.imag**2).mean(axis=1)))/h
    i=score.argmax()
    score[abs(z-z[i])<max(.4*h[i],.005*np.ptp(z.real))]=-np.inf
    j=score.argmax()
    if score[j]<-.45:
        return None
    def tangent(s):
        # Local graph derivative of the second coordinate with respect to
        # the first. The coordinate axis points into the cloud.
        x=b[s].real/h[s]
        v=b[s].imag/h[s]
        beta=np.linalg.lstsq(np.column_stack((x,x*x)),v,rcond=1.e-7)[0][0]
        return t[s]*np.exp(1j*np.arctan(beta))
    # Third landmark at a large geometric distance from either endpoint.
    u=np.minimum(abs(z-z[i]),abs(z-z[j])).argmax()
    return z[i],z[j],tangent(i),-tangent(j),z[u]


def linear(f,anchors,cut=None):
    """Batched complex solve. f is (# trials, k) in signed turns."""
    a,b,t,w,p=anchors
    e=np.exp(1j*TAU*f)
    r=e-1
    s=b-a
    k=f.shape[1]
    if k==2:
        v=np.column_stack((s/r[:,0],np.zeros(len(f))))
        h=np.column_stack((-r[:,1]/r[:,0],np.ones(len(f))))
    elif k==3:
        q=np.exp(1j*TAU*f*cut[:,None])-1
        h=np.cross(r,q)
        v=np.column_stack(((s*q[:,1]-(p-a)*r[:,1])/h[:,2],
                           ((p-a)*r[:,0]-s*q[:,0])/h[:,2],np.zeros(len(f))))
        h=h/h[:,2,None]
    else:
        raise ValueError("use two or three turns")
    # Solve for the remaining complex coefficient from endpoint normals.
    F=f*t.conjugate()
    G=e*f*w.conjugate()
    A=(h*F).sum(axis=1)
    B=(h*G).sum(axis=1)
    C=-(v*F).sum(axis=1).real
    D=-(v*G).sum(axis=1).real
    den=A.imag*B.real-A.real*B.imag
    x=(A.imag*D-C*B.imag)/den
    y=(A.real*D-C*B.real)/den
    co=v+h*(x+1j*y)[:,None]
    forward=((co*F).sum(axis=1).imag<0)&((co*G).sum(axis=1).imag<0)
    return co,forward


@lru_cache(maxsize=4)
def _grid(k,cap,detail):
    n=detail if k==3 else detail*3
    # Offset nonzero signed grid to avoid fitting at exactly periodic
    # endpoints. Every parameter is continuous in subsequent refinement.
    a=(np.arange(int(n*cap))+.5)/n
    grid=np.r_[-a[::-1],a]
    return np.asarray(list(combinations(grid,k)))


def _lookup(y,r):
    o=(y.min(axis=0)+y.max(axis=0))*.5
    step=r/180
    ix=np.rint((y-o)/step).astype(int)+256
    im=np.ones((513,513),dtype=bool)
    im[ix[:,0],ix[:,1]]=False
    table=distance_transform_edt(im)*step
    def score(z):
        sx=np.abs(z.real-o[0])
        sy=np.abs(z.imag-o[1])
        xx=np.rint((z.real-o[0])/step).astype(int)+256
        yy=np.rint((z.imag-o[1])/step).astype(int)+256
        d=table[xx.clip(0,512),yy.clip(0,512)] + np.maximum(0,np.maximum(sx,sy)-256*step)
        return np.sqrt((d*d).mean(axis=1))+.30*d.max(axis=1)
    return score


def seeds(y,k,*,cap=5,detail=5,keep=100):
    """The forward dictionary is scored on the whole geometry."""
    r=np.ptp(y,axis=0).max()/2
    landmarks=ends(y)
    if landmarks is None or r<=0:
        return []
    score=_lookup(y,r)
    grid=_grid(k,cap,detail)
    times=np.linspace(0,1,90)[1:-1]
    cuts=np.arange(1,5*detail)/(5*detail) if k==3 else np.array([.5])
    pool=[]
    for start in range(0,len(grid),1600):
        g=grid[start:start+1600]
        basis=np.exp(1j*TAU*g[:,None,:]*times[None,:,None])-1
        f=np.tile(g,(len(cuts),1))
        with np.errstate(divide="ignore",invalid="ignore"):
            c,ok=linear(f,landmarks,np.repeat(cuts,len(g)))
        idx=np.flatnonzero(ok & (np.max(abs(c),axis=1)<2*r))
        if not len(idx):
            continue
        for use in np.array_split(idx,1+len(idx)//1700):
            z=landmarks[0]+np.einsum('ijk,ik->ij',basis[use%len(g)],c[use])
            v=score(z)
            for j in v.argsort()[:keep]:
                i=use[j]
                pool.append((v[j],f[i],c[i],landmarks[0]-c[i].sum()))
    # The opposite distance matters, e.g. an arc can trace only one lobe.
    small=sample(y,190)
    ranked=[]
    for h,f,c,o in sorted(pool,key=lambda q:q[0])[:4*keep]:
        z=o+np.exp(1j*TAU*np.linspace(0,1,481)[:,None]*f)@c
        d=cKDTree(xy(z)).query(small)[0]
        ranked.append((h+np.sqrt(np.mean(d*d))+.30*d.max(),f,c,o))
    return sorted(ranked,key=lambda q:q[0])[:keep]


def sample(y,size):
    if len(y)<=size:
        return y
    # Spatial spread, independent of input permutation, without tracing a path.
    lo,hi=2.,max(4.,len(y)*2.)
    norm=(y-y.min(axis=0))/np.ptp(y,axis=0).max()
    out=y
    for _ in range(14):
        m=np.sqrt(lo*hi)
        cell=np.floor(m*norm).astype(int)
        _,ix=np.unique(cell,return_index=True,axis=0)
        if len(ix)<=size:
            lo=m
            out=y[ix]
        else:
            hi=m
    return out


def circle(y):
    o=y.mean(axis=0)
    q=y-o
    o=o+np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),(q*q).sum(axis=1),rcond=None)[0][:2]
    z=zz(y-o)
    a=np.sort(np.angle(z))
    gap=np.diff(np.r_[a,a[0]+TAU])
    j=gap.argmax()
    return np.array([1-gap[j]/TAU]),np.array([np.median(abs(z))*np.exp(1j*a[(j+1)%len(z)])]),complex(*o)
