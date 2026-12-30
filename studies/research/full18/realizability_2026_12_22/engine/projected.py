"""Projected proposals for assigned December clocks, verified separately.

Four geometry parameters enter the full vector Snell equations affinely.
Fit these for each choice of the 14 directional parameters. Search in
local coordinates that separate a wedge's leading angular kick from its
glass index. No floating result from this module establishes feasibility.
"""
from functools import lru_cache
from itertools import combinations
from time import perf_counter
import numpy as np
from scipy.optimize import linprog, lsq_linear

from . import fit


_G = np.array([12, 13, 16, 17])  # distance, shared gap, source offsets
_N = np.r_[0:12, 14:16]
_LO, _HI = fit._limits("december")
# A rounded tangent on the wrong side of the exact angle limit would
# fail even for an otherwise excellent proposal.
_HI[[3, 4, 5, 14, 15]] *= 1 - 1.e-13
_LO[14:16] = -_HI[14:16]


def _affine(x, t):
    """Return rows [constant,d,g,bx,by] for spot coordinates and travel.

    Complex numbers store the two transverse coordinates. At an interface
    p advances by length*q/h + (3+G-length)*q_out/z_out. The corresponding
    length in glass and remaining air travel are affine in p and G.
    """
    tx, ty = x[14:16]
    q = complex(tx, ty) / np.sqrt(1+tx*tx+ty*ty)
    a = np.zeros((5,t.size),complex)
    a[0], a[3], a[4] = 6*complex(tx,ty), 1, 1j
    guards = []
    for j in range(3):
        r,n = x[3+j],x[9+j]
        u = r*np.exp((2j*np.pi)*(x[6+j]+t*x[j]))
        h = np.sqrt(n*n - q.real*q.real - q.imag*q.imag)
        inc = h - u.real*q.real - u.imag*q.imag
        disc = inc*inc - (1+r*r)*(n*n-1)
        k = (n*n-1)/(inc+np.sqrt(disc))
        Q = q+k*u
        length = u.real*a.real + u.imag*a.imag
        length[0] += 3
        length *= h/inc
        air = -length
        air[0] += 3
        air[1 if j==2 else 2] += 1
        guards.extend((length,air))
        a += length*(q/h) + air*(Q/(h-k))
        q = Q
    return a.view(float).T, np.hstack(guards).T


def _project(x, t, y):
    """Box-constrained linear least squares, retaining rank-deficient seeds."""
    a, h = _affine(x,t)
    A = a[:,1:]
    b = y.ravel()-a[:,0]
    g = x[_G]
    g += np.linalg.lstsq(A,b-A@g,rcond=1e-12)[0]
    if np.any((g<_LO[_G]) | (g>_HI[_G])):
        g = lsq_linear(A,b,bounds=(_LO[_G],_HI[_G]),method="bvls").x
        g = np.clip(g,_LO[_G],_HI[_G])
    z = x.copy()
    z[_G] = g
    r = A@g-b
    travel = (h[:,1:]@g+h[:,0]).reshape(6,-1)
    bad = 20*np.minimum(travel-1e-9,0).sum(axis=0)
    if bad.min()<0:
        r = np.r_[r,bad]
    return z, r


def _linearize(x, t, r):
    """Projected Gauss-Newton on the current box face.

    A first-order perturbation in (n-1)*r is represented in tangent
    units. Use raw slopes for glasses near n=1, where the product loses
    an axis. A rejected step or active-set change is reprojected.
    """
    _,_,jac,_,dv = fit._rays(x,t,True)
    J = jac.reshape(-1,18)
    if r.size>2*t.size:
        J = np.vstack((J,20*dv))
    B = J[:,_N]
    change = x[9:12]>1.02
    factor = np.divide(x[3:6],x[9:12]-1,out=np.zeros(3),where=change)
    B[:,9:12] -= B[:,3:6]*factor
    free = (x[_G]>_LO[_G]+1e-10)&(x[_G]<_HI[_G]-1e-10)
    A = J[:,_G[free]]
    if A.shape[1]:
        B -= A@np.linalg.lstsq(A,B,rcond=1e-12)[0]
    return B


def _move(x, step):
    z = x.copy()
    z[_N] += step
    z[9:12] = np.clip(z[9:12],1,1.55)
    mask = (x[9:12]>1.02) & (z[9:12]>1.0001)
    z[3:6] *= np.where(mask,(x[9:12]-1)/np.maximum(1e-4,z[9:12]-1),1.)
    z[6:9] = (z[6:9]+.5)%1-.5
    return np.clip(z,_LO,_HI)


def _refine(seed,t,y,goal,stop,steps):
    """Recompute the optimal geometry after every trial in direction space."""
    scale = np.array([.1/max(1.,np.ptp(t))]*3+[.1]*3+[.05]*3+[.1]*3+[.02]*2)
    x,r = _project(seed,t,y)
    cost = r@r
    best,err = x,np.max(abs(r))
    damp = 1e-5
    for _ in range(steps):
        fit._check(stop)
        if err<=goal:
            break
        B = _linearize(x,t,r)*scale
        u,s,v = np.linalg.svd(B,full_matrices=False)
        rhs = u.T@r
        for _ in range(8):
            fit._check(stop)
            step = -v.T@((s/(s*s+damp*damp))*rhs)
            if abs(step).max()<1e-12:
                return best,err
            if abs(step).max()>2.5:
                damp *= 5
                continue
            z,res = _project(_move(x,scale*step),t,y)
            score = abs(res).max()
            if score<err:
                best,err = z,score
            new_cost = res@res
            if new_cost<cost:
                if cost-new_cost <= 1e-10*cost:
                    return best,err
                x,r,cost = z,res,new_cost
                damp = max(1e-8,damp*.2)
                break
            damp *= 5
        else:
            break
    return best,err


def _minimax(x,t,y,goal,stop):
    """Try an exact-model affine minimax LP with constraint generation.

    The five LP unknowns are four geometry shifts and the worst error.
    Geometry bounds are always present. Separate omitted travel signs and
    screen rows on each candidate. The LP tolerance has no proof role.
    """
    a,h = _affine(x,t)
    g = x[_G]
    A,H = a[:,1:],h[:,1:]
    r = a[:,0]+A@g-y.ravel()
    travel = h[:,0]+H@g
    if abs(r).max()<=goal and travel.min()>0:
        return x
    count = min(64,len(r))
    active = np.argpartition(abs(r),-count)[-count:]
    guards = np.flatnonzero(travel<=1e-8)
    bounds = [*zip(_LO[_G]-g,_HI[_G]-g),(0,None)]
    # Scaling improves the behavior of absolute feasibility tolerances
    # at micrometre and sub-micrometre error levels.
    scale = 1./max(1e-5,goal)
    best,score = None,np.inf
    for _ in range(8):
        fit._check(stop)
        B = np.vstack((A[active],-A[active],-H[guards]))
        C = np.zeros((len(B),5))
        C[:,:4] = scale*B
        C[:2*len(active),4] = -1
        b = scale*np.r_[-r[active],r[active],travel[guards]-1e-8]
        lp = linprog([0.,0.,0.,0.,1.],A_ub=C,b_ub=b,bounds=bounds,
                     method="highs-ds",options={"presolve":False})
        if not lp.success:
            break
        z = x.copy()
        z[_G] = np.clip(g+lp.x[:4],_LO[_G],_HI[_G])
        delta = z[_G]-g
        errors = abs(r+A@delta)
        miss = np.flatnonzero(travel+H@delta<1e-9)
        if not len(miss) and errors.max()<score:
            best,score = z,errors.max()
            if score<=goal or score<=lp.fun/scale+1e-10/scale:
                break
        rows = np.union1d(active,np.argpartition(errors,-count)[-count:])
        signs = np.union1d(guards,miss)
        if len(rows)==len(active) and len(signs)==len(guards):
            break
        active,guards = rows,signs
    return best


def _polish(x,t,y,goal,stop):
    """Adjust near-contact rows in the 14-dimensional projected tangent."""
    scale = np.array([.1/max(1.,np.ptp(t))]*3+[.1]*3+[.05]*3+[.1]*3+[.02]*2)
    for _ in range(5):
        x = _minimax(x,t,y,goal,stop)
        if x is None:
            return None
        r = (fit.forward(x,t)-y).ravel()
        if abs(r).max()<=goal:
            return x
        if not np.isfinite(r).all():
            return None
        fit._check(stop)
        offset = r-np.clip(r,-.99*goal,.99*goal)
        active = offset!=0
        B = _linearize(x,t,r)[active]*scale
        d = np.linalg.lstsq(B,-offset[active],rcond=1e-3)[0]
        x = _move(x,scale*d/max(1.,abs(d).max()))
    return None


@lru_cache(maxsize=1)
def _triples():
    return np.array(list(combinations(range(56),3)))


def _short(t,z):
    """Screen three signed tones jointly on short, poorly resolved arcs.

    Centering removes the complex DC term. All 27,720 small systems
    are drawn from one Gram matrix. Penalizing large coefficients helps
    to avoid unstable fits with mutually cancelling tones. This grid
    only selects starts, the nonlinear iterations use continuous rates.
    """
    freq = np.r_[-28:0,1:29]/8
    rows = _triples()
    basis = np.exp((2j*np.pi)*t[:,None]*freq)
    means = basis.mean(axis=0)
    H = basis-means
    G = H.conj().T@H
    rhs = (H.conj().T@(z-z.mean()))[rows]
    A = G[rows[:,:,None],rows[:,None,:]]
    c = np.linalg.solve(A+1e-8*np.eye(3),rhs[:,:,None])[:,:,0]
    dc = z.mean()-(means[rows]*c).sum(axis=1)
    power = np.sum(abs(c)**2,axis=1)
    # Squared error up to the same data-only additive constant.
    loss = -((c.conj()*rhs).real.sum(axis=1)+1e-8*power)/len(t)
    score = loss+.003**2*(abs(dc)**2+power)
    for i in np.argsort(score)[:6]:
        order = np.argsort(-abs(c[i]))
        yield freq[rows[i,order]],dc[i],c[i,order]


def _split_lines(f,dc,amp):
    """Suggest a repeated rate when the third extracted line is weak.

    A single complex amplitude c can hide two adjacent rotors contributing
    a*c and (1-a)*c. Try both strong lines and both relative orientations.
    The subsequent nonlinear solve can separate their rates continuously.
    """
    if len(f)!=3:
        return
    first,second,third = np.argsort(-abs(amp))
    if abs(amp[second])==0 or abs(amp[third])>.04*abs(amp[second]):
        return
    for a in (.5-.5j,.5+.5j,-1j/3,1j/3,1-1j/3,1+1j/3):
        for i,k in ((first,second),(second,first)):
            c = amp[i]
            parts = np.array([a*c,(1-a)*c,amp[k]])
            yield next(fit._seeds(f[[i,i,k]],dc,parts,_LO,_HI,125.))


def _search(y,t,eps,stop):
    order = np.argsort(t)
    y,t = y[order],t[order]
    center = .5*t[0]+.5*t[-1]
    t = t-center
    u,means,spread = fit._work_rows(t,y)
    if spread>2*eps+1e-10:
        return
    if len(u)>2048:
        rows = np.linspace(0,len(u)-1,2048,dtype=int)
        u,means = u[rows],means[rows]
    z = means[:,0]+1j*means[:,1]
    f,dc,amp,_ = fit._lines(u,z,min(3,len(z)-1),stop)
    rows = np.linspace(0,len(t)-1,min(256,len(t)),dtype=int)
    goal = max(1e-12,eps*(1-1e-8))
    near = max(1e-8,goal)

    def finish(x):
        fit._check(stop)
        e = np.max(abs(fit.forward(x,t)-y))
        stage = "variable_projection"
        if not np.isfinite(e):
            return
        if e>goal and eps>1e-9 and e<4*goal:
            trial = _polish(x,t,y,goal,stop)
            if trial is not None:
                x,stage = trial,"minimax_projection"
                e = np.max(abs(fit.forward(x,t)-y))
        if e<=near:
            x = x.copy()
            x[6:9] = (x[6:9]-center*x[:3]+.5)%1-.5
            yield stage,x

    if 2<=len(u)<=16 and np.ptp(u)<=1:
        # Compare a few amplitude-ordered starts first. Other physical
        # orders are still tried by the general initialization below.
        starts = []
        for triple in _short(u,z):
            fit._check(stop)
            seeds = list(fit._seeds(*triple,_LO,_HI,125.))
            starts.extend(seeds[1:])
            x,err = _refine(seeds[0],t,y,goal,stop,30)
            if err<=max(1.5*goal,near):
                yield from finish(x)
    else:
        starts = []
    if len(u)>16:
        for seed in _split_lines(f,dc,amp):
            fit._check(stop)
            x,err = _refine(seed,t[rows],y[rows],goal,stop,12)
            if err<=max(1.2*goal,near):
                if err>goal:
                    x,err = _refine(x,t,y,goal,stop,20)
                yield from finish(x)
    for distance in (125.,70.,190.):
        rank = []
        for seed in fit._seeds(f,dc,amp,_LO,_HI,distance):
            fit._check(stop)
            x,err = _refine(seed,t[rows],y[rows],goal,stop,6)
            if err<=max(1.5*goal,near):
                yield from finish(x)
            rank.append((err,x))
        for _,seed in sorted(rank,key=lambda item:item[0]):
            fit._check(stop)
            x,err = _refine(seed,t,y,goal,stop,20)
            if err<=max(4*goal,near):
                yield from finish(x)
    for seed in starts:
        fit._check(stop)
        x,err = _refine(seed,t,y,goal,stop,30)
        if err<=max(1.5*goal,near):
            yield from finish(x)


def proposals(p,stop):
    """Yield (stage, scanner, original times) until an absolute deadline.

    Small residuals near zero are passed through for interval Newton.
    A replay on the input is mandatory even at positive tolerance.
    """
    if (p.prior!="december" or p.mode not in ("timed","grid")
            or not p.ordered or not p.points or perf_counter()>=stop):
        return
    slots = p.slots
    if not p.legal_times(slots):
        return
    try:
        y,t,eps = np.asarray(p.points,float),np.asarray(slots,float),float(p.epsilon)
        if not (np.isfinite(y).all() and np.isfinite(t).all() and np.isfinite(eps)):
            return
        with np.errstate(all="ignore"):
            for stage,x in _search(y,t,eps,stop):
                yield stage,x,slots
    except (fit._Deadline,np.linalg.LinAlgError,FloatingPointError,OverflowError):
        return
