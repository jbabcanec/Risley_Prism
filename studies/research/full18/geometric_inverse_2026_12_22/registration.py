"""Eliminate a common translation and scale by the support function.

One method for all phase dictionaries. Both the target and the template
are put in the same intrinsic coordinates, independent of any optical origin.
Use only to propose. No sensor order and no prescribed ratios are accepted.
"""
import numpy as np
from math import gcd
from itertools import permutations
from scipy.spatial import cKDTree
from . import shape,free
from .landmarks import zz,xy,_lookup,TAU,snell


def canonical(z,n=48):
    """Rows of complex point sets. First two harmonics of convex support."""
    unit=np.exp(1j*TAU*np.arange(n)/n)
    h=np.maximum.reduce(z.real[:,:,None]*unit.real+z.imag[:,:,None]*unit.imag,axis=1)
    return 2*(h@unit)/n,h.mean(axis=1)


def _templates(y,k,cap,detail):
    if k==1:
        yield (1,),np.ones((1,1),complex)
    elif k==2:
        w=np.linspace(0,1,4*detail+1)[1:-1]
        a=np.column_stack((w,1-w))
        for key in shape.old._families(k,cap):
            yield key,a
    else:
        # One coarse shape pass to prune internal amplitude coordinates.
        groups={}
        for _,key,c,_ in shape._pool(y,k,cap,detail):
            groups.setdefault(key,[]).append(c)
        for key,co in groups.items():
            yield key,np.asarray(co[:3])


def _registered(y,k,cap,detail,keep):
    z=zz(y)
    center,scale=canonical(z[None,:])
    origin=center[0]
    r=scale[0]
    screen=_lookup(y-origin.real*np.array([1.,0.])-origin.imag*np.array([0.,1.]),
                   np.ptp(y,axis=0).max()*.5)
    bag=[]
    for key,C in _templates(y,k,cap,detail):
        base=C@shape._basis(key,191).T
        o,h=canonical(base)
        if k==1:
            m=1
        else:
            # For integer turns the exact paraxial image is invariant under
            # a common rotation of 1/m, m=gcd of all pairwise differences.
            m=gcd(*(abs(v-key[0]) for v in key[1:]))
        n=1 if k==1 else int(np.ceil(96/m))
        rot=np.exp(1j*TAU*np.arange(n)/(n*m))
        factor=rot[None,:]*(r/h)[:,None]
        u=(base-o[:,None])[:,None,:]*factor[:,:,None]
        metric=screen(u.reshape(-1,len(base[0])))
        j=metric.argmin()
        i,t=divmod(j,n)
        factor=factor[i,t]
        bag.append((metric[j],np.array(key),factor*C[i],origin-factor*o[i]))
    return sorted(bag,key=lambda row:row[0])[:keep]


def recover(points,eps,*,cap=12,counts=(1,2,3),width=4,detail=7):
    """Numerically score complete cycles at each count. No claims of minima."""
    y=np.unique(np.asarray(list(points),float),axis=0)
    if y.ndim!=2 or y.shape[1]!=2 or len(y)<3 or not np.isfinite(y).all() or float(eps)<0:
        raise ValueError("nonempty drawing and error allowance required")
    tree=cKDTree(y)
    r=.5*max(np.ptp(y,axis=0))
    thin=zz(shape._spread(y,880))
    result={}
    for k in counts:
        seeds=_registered(y,k,cap,detail,max(12,width*4))
        refined=[]
        for _,f,c,center in seeds:
            score,a,b=shape._coarse(tuple(f),c,center,thin,tree,r)
            refined.append((score,f,a,b))
        bag=[]
        for _,f,c,center in sorted(refined,key=lambda t:t[0])[:width]:
            for perm in permutations(range(k)):
                x=free.design(k,f,c,perm)
                t=shape._physical(x,center,k,tree,thin,r,10)
                if np.isfinite(t[0]):
                    bag.append(t)
        final=[]
        for _,x,s in sorted(bag,key=lambda q:q[0])[:width]:
            a=shape._evaluate(x,s,y,tree)
            if a is not None:
                final.append(a)
            _,u,b=shape._physical(x,s,k,tree,zz(y),r,11,hard=True)
            a=shape._evaluate(u,b,y,tree)
            if a is not None:
                final.append(a)
        if final:
            result[k]=min(final,key=lambda t:t["score"])
    return result
