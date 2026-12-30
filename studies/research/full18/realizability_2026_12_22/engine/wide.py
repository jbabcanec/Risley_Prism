"""Two angular degrees of freedom with all three wedges active.

Search accelerator. The strict receipt always checks the resulting actual
constant-speed trajectory, including the proposed times after rounding.
"""
from math import ceil
from time import perf_counter
import numpy as np

from .fast_disk import _schedule
from .fit import _rays


def _bench(n,gap):
    return [0.]*3+[.324]*3+[0.]*3+[n]*3+[200.,gap]+[0.]*4


def _center(x):
    """Cancel at the origin with outer turns c-b, c+b."""
    z = np.array([-1/3,1/3])
    for _ in range(10):
        x[6],x[8] = z
        value,ok,j,_,_ = _rays(x,np.zeros(1),True)
        if not ok[0]:
            return None
        if np.max(abs(value)) < 1e-11:
            return z.mean(),(z[1]-z[0])/2
        z -= np.linalg.solve(j[0][:,[6,8]],value[0])
    return None


def _inverse(x,z,c,edge,stop):
    zero = np.zeros(z.size)
    def base(b,derivative=False):
        x[6],x[8] = c-b,c+b
        f,ok,j,_,_ = _rays(x,zero,derivative)
        return f[:,0]+1j*f[:,1],ok,j

    target = abs(z)
    if np.max(target)>abs(base(0.)[0][0])+1e-9:
        return None
    lo,hi = zero,np.full_like(zero,edge)
    # Only endpoint bracketing and continuity matter, not monotonicity.
    for _ in range(46):
        if perf_counter()>=stop:
            return None
        b = (lo+hi)/2
        outside = abs(base(b)[0])>=target
        lo,hi = np.where(outside,b,lo),np.where(outside,hi,b)
    b = (lo+hi)/2
    f,ok,j = base(b,True)
    if not ok.all():
        return None
    a = (np.angle(z)-np.angle(f))/(2*np.pi)
    jb = j[:,:,8]-j[:,:,6]
    return a,b,2j*np.pi*z,(jb[:,0]+1j*jb[:,1])*np.exp(2j*np.pi*a)


def _residues(x,z,c,a,b,j1,j2,h,d,eps):
    # At phase a+j the fast common angle is exact. Choose the closest
    # slow angle, then slide a small distance along this same orbit.
    j = np.rint(h*d*b-a)
    q = a+j
    miss = (h*q/d-b)*j2
    tangent = j1+h*j2/d
    slide = -np.real(miss*np.conj(tangent))/np.maximum(abs(tangent)**2,1e-20)
    q = (q+np.clip(slide,-.01,.01))%d
    x[6:9] = (c+q*(1-h/d),q,c+q*(1+h/d))
    f,ok,*_ = _rays(x,np.zeros(z.size),False)
    if ok.all() and max(np.max(abs(f[:,0]-z.real)),np.max(abs(f[:,1]-z.imag)))<eps:
        return q
    return None


def proposals(p,points,epsilon,stop):
    if epsilon<=0 or perf_counter()>=stop:
        return
    z = points[:,0]+1j*points[:,1]
    designs = [(1.55,15.)] if p.prior=="december" else [(1.55,15.),(1.65,5.)]
    for n,gap in designs:
        x = _bench(n,gap)
        center = _center(x)
        if center is None:
            continue
        c,edge = center
        sol = _inverse(x,z,c,edge,stop)
        if sol is None:
            continue
        a,b,j1,j2 = sol
        # Required pitch estimate from the part of radial motion normal
        # to the common rotation. At the axis use the full derivative.
        cost = np.where(abs(j1)>1e-8,abs(np.imag(j2*np.conj(j1)))/abs(j1),abs(j2))
        scale = np.max(cost)/(2*epsilon)
        options = []
        for h in (1,-1):
            for factor in (.92,1.01,1.3,2.5):
                if perf_counter()>=stop:
                    return
                d = max(2,ceil(min(2.**46,scale*factor)))
                q = _residues(x,z,c,a,b,j1,j2,h,d,epsilon)
                if q is None:
                    continue
                if p.prior=="december":
                    sign,start,times = _schedule(np.vstack((q,q)),d,p.ordered)
                    times *= (d+1)/d
                else:
                    sign,start = 1.,0.
                    if p.ordered:
                        q = q+d*np.r_[0,np.cumsum(np.diff(q)<=0)]
                    times = q*((d+1)/(3.5*d))
                if p.deadline is not None and times.max()>float(p.deadline):
                    continue
                ratio = np.array([1-h/d,1.,1+h/d])
                scanner = _bench(n,gap)
                scanner[:3] = np.clip(sign*ratio*(3.5*d/(d+1)),-3.5,3.5)
                scanner[6:9] = (start*ratio+np.array([c,0.,c])+.5)%1-.5
                options.append((times.max(),scanner,times))
                break
        for _,scanner,times in sorted(options,key=lambda u:u[0]):
            yield scanner,times
