"""Search complete centered scans from an unordered drawing.

Only proposals. The paraxial basis and nearest-neighbour scores carry
no decision authority. Confirmation uses the physical coupled model.
"""
from itertools import combinations, permutations
from math import gcd, ceil

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.optimize import brentq
from research.full18.realizability_2026_12_22.engine import fit as snell

TAU = 2*np.pi
PERIOD = 8


def _xy(z):
    return np.column_stack((z.real,z.imag))


def _complex(y):
    return y[:,0]+1j*y[:,1]


def _basis(turns,n):
    return np.exp(1j*TAU*np.arange(n)[:,None]*np.array(turns)[None,:]/n)


def _triangle(m):
    return np.asarray([(i,j,m-i-j) for i in range(1,m-1)
                       for j in range(1,m-i)],float)/m


def _families(count,cap):
    for k in combinations([i for i in range(-cap,cap+1) if i],count):
        if k<tuple(-m for m in k[::-1]) or gcd(*k)>1:
            continue
        yield k


def _spokes(y,tree,r,eps,n):
    if n==1:
        return True
    # Dropping candidates here cannot produce a negative decision.
    z = _complex(y)*np.exp((TAU*1j)/n)
    return np.percentile(tree.query(_xy(z))[0],97)<max(2.2*eps,.008*r)


def _outer(z):
    """Estimate a farthest point from a narrow arc near the outer envelope."""
    r = abs(z)
    i = r.argmax()
    near = z[abs(z-z[i])<.048*r[i]]
    if len(near)<6:
        return z[i]
    u = np.angle(near/z[i])
    if np.ptp(u)<.015:
        return z[i]
    p = np.polyfit(u,abs(near),2)
    if p[0]>=-1.e-6:
        return z[i]
    t = -p[1]/(2*p[0])
    if abs(t)>.04:
        return z[i]
    return np.polyval(p,t)*np.exp(1j*(np.angle(z[i])+t))


def _grid(turns,outer,rmin,detail):
    """Fix time and rotation by aligning the outermost point.

    With p<q<r, at a time where p and r align the q phase can be
    represented in [-pi/v,pi/v], v=(r-p)/gcd(q-p,r-p).
    """
    k = np.array(turns)
    if len(k)==2:
        a = abs(outer)
        return outer*np.array([[a+rmin,a-rmin],[a-rmin,a+rmin]])/(2*a)
    g = gcd(k[1]-k[0],k[2]-k[0])
    u,v = (k[1:]-k[0])//g
    m = max(6,ceil(detail*(1+abs(k[0])/g/v)*2.6/v))
    phase = np.arange(-m,m)*np.pi/(v*m)
    weights = _triangle(detail)
    a,b,c = weights.T
    # Find the maximum over one period of the relative motion. Locate
    # the basin first, then use the derivative of squared radius.
    samples = int(24*v)
    t = np.arange(samples)*(TAU/samples)
    scores = ((np.cos(phase[:,None]+u*t)[:,None,:]*(a*b)[None,:,None])
              +np.cos(v*t)[None,None,:]*(a*c)[None,:,None]
              +np.cos((v-u)*t-phase[:,None])[:,None,:]*(b*c)[None,:,None])
    h = t[scores.argmax(axis=2)]
    r = phase[:,None]
    for _ in range(3):
        i,j,l = r+u*h,v*h,(v-u)*h-r
        numerator = u*a*b*np.sin(i)+v*a*c*np.sin(j)+(v-u)*b*c*np.sin(l)
        denom = u*u*a*b*np.cos(i)+v*v*a*c*np.cos(j)+(v-u)**2*b*c*np.cos(l)
        h -= np.clip(numerator/np.maximum(denom,1.e-9),-TAU/samples,TAU/samples)
    w = np.stack([np.broadcast_to(a,h.shape),b*np.exp(1j*(r+u*h)),c*np.exp(1j*v*h)],axis=-1)
    return (w*outer/w.sum(axis=-1,keepdims=True)).reshape(-1,3)


def _raster(y,r):
    # Square distance lookup for the coarse ranking.
    n = 200
    fg = np.ones((2*n+1,2*n+1),bool)
    idx = np.rint(y*((n-2)/r)).astype(int)+n
    fg[idx[:,0],idx[:,1]] = False
    return distance_transform_edt(fg)*(r/(n-2)),n


def _rank(turns,co,table,n,r,rmin):
    trig = _basis(turns,max(104,30*max(map(abs,turns))))
    result = []
    for i in range(0,len(co),768):
        z = co[i:i+768]@trig.T
        a = np.rint(z.real*((n-2)/r)).astype(np.int32)+n
        b = np.rint(z.imag*((n-2)/r)).astype(np.int32)+n
        d = table[a.clip(0,2*n),b.clip(0,2*n)]
        score = np.mean(d*d,axis=1)+.12*np.max(d,axis=1)**2
        score += .12*(np.maximum(0,abs(z).min(axis=1)-rmin-.012*r))**2
        result.append(score)
    return np.concatenate(result)


def _cloud(y,r,limit=520):
    # Preserve coverage of the drawing while limiting the effect of
    # uneven density, duplicated pixels and the cost of reverse matches.
    u = y
    for n in (150,96,66,48,34,24):
        idx = np.unique(np.rint(y*n/r).astype(int),axis=0,return_index=True)[1]
        if len(idx)<limit*.70:
            break
        u = y[idx]
        if len(idx)<=limit:
            break
    return u


def _residual(z,tangent,y,tree,thin):
    """Both directions use normal displacement to discard phase speed."""
    a = _xy(z)
    da,ia = tree.query(a)
    db,ib = cKDTree(a).query(thin)
    ids = np.concatenate((np.arange(len(z)),ib))
    delta = np.concatenate((z-_complex(y[ia]),z[ib]-_complex(thin)))
    w = tangent[ids]
    p = 1j*w/np.maximum(1.e-12,abs(w))
    d = (p.conj()*delta).real
    score = np.sqrt(np.mean(da*da)+np.mean(db*db))+.35*max(da.max(),db.max())
    return ids,d,p,score


def _polish(turns,coeff,y,tree,thin,r,steps):
    """Project each residual off the local curve tangent."""
    n = max(360,100*max(map(abs,turns)))
    B = _basis(turns,n)
    J = np.column_stack([B,B*1j])
    k = np.asarray(turns)
    best = (np.inf,coeff)
    for i in range(steps):
        z = B@coeff
        tangent = B@(1j*k*coeff)
        ids,d,p,score = _residual(z,tangent,y,tree,thin)
        if score<best[0]:
            best = score,coeff
        A = (p.conj()[:,None]*J[ids]).real
        h = np.linalg.solve(A.T@A+.002*len(ids)*np.eye(len(k)*2),A.T@d)
        if np.linalg.norm(h)<r*2e-5:
            break
        coeff = coeff-(h[:len(k)]+1j*h[len(k):])
    return best


def _harmonics(y,count,cap,eps,detail,width):
    z = _complex(y)
    outer = _outer(z)
    r,rmin = abs(z).max(),abs(z).min()
    tree = cKDTree(y)
    thin = _cloud(y,r)
    table,n = _raster(y,r)
    # A one-sided score rewards tracing just a subset of the drawing.
    # Use a spatially spread target to reject those false shortcuts.
    d = np.full(len(thin),np.inf)
    pick = []
    for _ in range(min(len(thin),64)):
        i = int(d.argmax())
        pick.append(i)
        d = np.minimum(d,((thin-thin[i])**2).sum(axis=1))
    probes = thin[pick]
    sym = {}
    pool=[]
    for k in _families(count,cap):
        g = gcd(*(j-k[0] for j in k[1:]))
        if g not in sym:
            sym[g] = _spokes(y,tree,r,eps,g)
        if not sym[g]:
            continue
        co = _grid(k,outer,rmin,detail)
        scores = _rank(k,co,table,n,r,rmin)
        if count==3:
            top = np.argsort(scores)[:max(42,6*width)]
            loops = co[top]@_basis(k,384).T
            for j,loop in enumerate(loops):
                dist = cKDTree(_xy(loop)).query(probes)[0]
                scores[top[j]] += np.mean(dist*dist)+.25*dist.max()**2
            choices = top[np.argsort(scores[top])]
        else:
            choices = np.argsort(scores)
        for i in choices[:width]:
            pool.append((scores[i],k,co[i]))
    pool.sort(key=lambda v:v[0])
    refined = []
    for _,k,w in pool[:max(20,width*9)]:
        score,w = _polish(k,w,y,tree,thin,r,12)
        refined.append((score,k,w))
    refined.sort(key=lambda v:v[0])
    kept=[]
    for score,k,w in refined:
        if any(key==k and max(abs(abs(w)-abs(other)))<.014*r for _,key,other in kept):
            continue
        kept.append((score,k,w))
        if len(kept)>=width:
            break
    return kept


def _layout(k,w,perm,screen=45.,gap=4.,index=1.5):
    n = len(k)
    idx = np.asarray(perm,dtype=int)
    x = np.zeros(18)
    x[:n] = np.asarray(k)[idx]/PERIOD
    x[6:6+n] = np.angle(w[idx])/TAU
    x[9:12] = 1.
    x[9:9+n] = index
    x[12:14] = screen,gap
    lever = screen+gap*(2-np.arange(n))+np.array([sum(3/x[10+i:12]) for i in range(n)])
    x[3:3+n] = np.minimum(.30,abs(w[idx])/(lever*(index-1)))
    return x


def _circle(y):
    radius = np.linalg.norm(y,axis=1)
    aim = .5*(radius.min()+radius.max())
    x = _layout((1,),np.array([aim+0j]),(0,))
    def diff(r):
        x[3] = r
        return snell.forward(x,[0])[0,0]-aim
    for d in (45.,100.,200.):
        x[12] = d
        if diff(.32)>=0:
            x[3] = brentq(diff,0,.32)
            return x.copy()
    return None


def _score(x,y,tree,samples):
    z = snell.forward(x,np.arange(samples)*PERIOD/samples)
    if not np.isfinite(z).all():
        return np.inf
    return max(tree.query(z)[0].max(),cKDTree(z).query(y)[0].max())


def _physical(x,y,tree,thin,r,steps):
    n = np.count_nonzero(x[3:6])
    ids_x = list(range(3,3+n))+list(range(6,6+n))
    t = np.arange(800)*PERIOD/800
    best = (np.inf,x)
    for _ in range(steps):
        pos,valid,J,*_ = snell._rays(x,t,True)
        if not valid.all():
            break
        velocity = _complex(J[:,:,6:9]@x[:3])
        ids,d,p,score = _residual(_complex(pos),velocity,y,tree,thin)
        if score<best[0]:
            best = score,x
        A = (J[:,0,ids_x]+1j*J[:,1,ids_x])[ids]
        A = (A*p.conj()[:,None]).real
        scale = np.linalg.norm(A,axis=0)+1.e-12
        A = A/scale
        delta = np.linalg.solve(A.T@A+.001*np.eye(2*n),A.T@d)/scale
        if np.linalg.norm(delta)<2.e-7:
            break
        x = x.copy()
        x[ids_x] -= delta
        x[3:3+n] = np.clip(x[3:3+n],1.e-7,.324)
        x[6:6+n] = (x[6:6+n]+.5)%1-.5
    return best


def candidates(points,count,eps,*,cap=5,detail=14,width=4):
    """Yield proposed scanner vectors in a deterministic order, without labels."""
    y = np.unique(np.asarray(points,float),axis=0)
    r = np.linalg.norm(y,axis=1).max()
    if r==0:
        return
    if count==1:
        x = _circle(y)
        if x is not None:
            yield x
        return
    tree = cKDTree(y)
    thin = _cloud(y,r)
    ranking = _harmonics(y,count,cap,float(eps),detail,width)
    pool = []
    for s,k,w in ranking:
        for order in permutations(range(count)):
            x = _layout(k,w,order)
            _,x = _physical(x,y,tree,thin,r,7)
            merit = _score(x,y,tree,4800)
            if np.isfinite(merit):
                pool.append((merit,x))
        if pool and min(p[0] for p in pool)<float(eps)*.92:
            break
    for _,x in sorted(pool,key=lambda z:z[0])[:width]:
        yield x
