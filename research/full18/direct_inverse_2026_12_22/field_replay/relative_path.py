"""A geometry-based speed proposal for centered, axial two-slot scans.

Relative phase advances uniformly. An added common angle rotates the whole
exact ray by that angle. A periodic dynamic program on the rotation grid
gives a start without any time stamps or motor labels. Sampled scores are
only diagnostics. Verification is independent of the fitting grid.
"""
import replay as R
from replay import np, fit, Q
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, uniform_filter1d, map_coordinates

TAU = 2*np.pi


def z(y):
    return y[...,0]+1j*y[...,1]


def xy(x):
    return np.column_stack((x.real,x.imag))


def digraph(y, v, k, unit, speed, *, prior=.02, drift=.1):
    """Find periodic, bounded common-angle changes with a fixed phase anchor."""
    n = len(v)
    lo, hi = speed
    u = 4
    h = 1/(n*u)
    L,H = int(np.ceil(lo*u)), int(np.floor(hi*u))
    if not L <= 0 <= H:
        raise ValueError("unusable step bounds")
    base = cKDTree(xy(y)).query(xy(v))[0]
    # Anchor halfway around a stretch already supported by the observations.
    offset = int(np.argmin(uniform_filter1d(
        (base/unit)**2 - .001*(abs(v)/unit)**2, n//6, mode="wrap")))
    span = int(np.ceil(.5*n*u/abs(k[0]-k[1])))
    delta = h*np.arange(-span,span+1)
    rot = np.exp(1j*TAU*delta)
    # Coarse distances from the polar grid to the image in units of the target tolerance.
    scale=10/unit
    half=int(np.ceil(max(abs(y).max(),abs(v).max())*scale))+3
    idx=np.rint(xy(y)*scale).astype(int)+half
    grid=np.ones((2*half+1,2*half+1),bool)
    grid[idx[:,0],idx[:,1]]=False
    pred=np.roll(v,-offset)[:,None]*rot[None,:]
    distance=map_coordinates(distance_transform_edt(grid),
        [pred.real*scale+half,pred.imag*scale+half],order=1)/10
    cost=distance**2+.18*distance**4 + drift*(delta[None,:]*abs(k[0]-k[1]))**2
    moves=np.arange(L,H+1)
    penalty=prior*(moves/u)**2
    old=np.full(len(delta),np.inf)
    old[span]=0
    paths=np.empty((n,len(delta)),dtype=np.int16)
    ids=np.arange(len(delta))[None,:]-moves[:,None]
    ids[(ids<0)|(ids>=len(delta))]=len(delta)
    for i in range(n):
        options=np.append(old,np.inf)[ids]+penalty[:,None]
        pick=options.argmin(axis=0)
        old=options[pick,np.arange(len(delta))]+cost[(i+1)%n]
        paths[i]=moves[pick]
    output=np.zeros(n)
    j=span
    for i in reversed(range(n)):
        j-=paths[i,j]
        output[i]=delta[j]
    if j!=span:
        raise ArithmeticError("periodic path error")
    return np.roll(output,offset)


def series(d,order):
    b=np.fft.rfft(d)/len(d)
    j=np.arange(1,order+1)
    return np.r_[b[0].real, -2*b[j].imag, 2*b[j].real]


def basis(t,order):
    h=TAU*np.arange(1,order+1)
    a=t[:,None]*h[None,:]
    return (np.column_stack((np.ones(len(t)),np.sin(a),np.cos(a))),
            np.column_stack((np.zeros(len(t)),h*np.cos(a),-h*np.sin(a))))


def source(tag):
    pts,p=next((pts,p) for k,pts,p in R.source_masks() if k==tag)
    y=z(np.asarray(pts,float)/float(p))
    row=R.read(R.HERE/'ratio_replay.json')['panels'][tag]['verified']
    x=np.array([float(Q(q)) for q in row['turns_then_static']])
    return y,x,float(p)


def sample(y, v):
    a = cKDTree(xy(y)).query(xy(v))[0]
    b = cKDTree(xy(v)).query(xy(y))[0]
    return np.array([a.max(),b.max(),np.sqrt(np.mean(b**2))])


def smooth_fit(y,x,pitch,d,order,*,steps=15,ripple=.30,shift_budget=.06,stop=.96,
               fixed_glass=False):
    """Minimize the sampled two-way error in a trust region.

    The phase correction is common to both rotors. Bound relative motor
    speeds under a simultaneous change of clock, using a linear constraint
    on derivatives. The curve itself is independent of that time change.
    """
    from scipy.optimize import linprog
    k=x[:2].copy()
    mean=.5*(1/k[0]+1/k[1])
    half=.5*abs(1/k[0]-1/k[1])
    target=max(abs(y))/20
    a=series(d,order)
    origin=np.r_[np.zeros(2), x[3:5], np.zeros_like(a)]
    u=origin.copy()
    # Start at the shape, and let the speed constraints project the fit.
    u[4:]=a
    n=4096
    t=np.arange(n)/n
    b,_=basis(t,order)
    _,D=basis(np.arange(256)/256,order)
    tree=cKDTree(xy(y))
    def evaluate(u, jac):
        g=x.copy()
        g[3:5]=u[2:4]
        pos,valid,J,*_=fit._rays(g,t,jac)
        if not valid.all():
            raise ValueError('Bad optical proposal')
        rot=np.exp(1j*TAU*(b@u[4:]))
        v=z(pos)*rot/pitch
        path=v+complex(*u[:2])
        if jac:
            jacob=np.column_stack((np.ones(n),np.full(n,1j),
                (J[:,0,3:5]+1j*J[:,1,3:5])*rot[:,None]/pitch,1j*TAU*v[:,None]*b))
        qq=xy(path)
        f=path-y[tree.query(qq)[1]]
        h=cKDTree(qq).query(xy(y))[1]
        i=np.stack(((h-1)%n,h))
        j=(i+1)%n
        v=path[j]-path[i]
        w=np.clip(((y-path[i])*v.conj()).real/np.maximum(1.e-20,abs(v)**2),0,1)
        delta=path[i]+w*v-y
        choose=abs(delta).argmin(axis=0),np.arange(len(y))
        g=delta[choose]
        score=max(abs(f).max(),abs(g).max())
        if not jac:
            return score
        mats=[]
        for err,I,J,W in [(f,np.arange(n),np.arange(n),np.zeros(n)),(g,i[choose],j[choose],w[choose])]:
            # Enforce the largest residual on each side of each arc.
            tan=path[(I+1)%n]-path[(I-1)%n]
            group=I*192//n*2+((tan.conj()*err).imag>0)
            m=np.full(384,-np.inf)
            np.maximum.at(m,group,abs(err))
            use=np.flatnonzero(abs(err)>=m[group])
            if len(use)>220:
                use=use[np.argsort(-abs(err[use]))[:220]]
            normal=(err[use]/np.maximum(abs(err[use]),1.e-12)).conj()
            M=jacob[I[use]]+(jacob[J[use]]-jacob[I[use]])*W[use,None]
            mats.append(np.column_stack(((M*normal[:,None]).real,abs(err[use]))))
        return score,np.vstack(mats)
    turn=np.arange(1,order+1)
    step=np.r_[.45*target,.45*target,.003,.003,.01,.015/turn,.015/turn]
    low=np.r_[-20*target*shift_budget*np.ones(2),x[3:5]*.84,np.full(len(a),-.125)]
    high=np.r_[20*target*shift_budget*np.ones(2),np.minimum(.324,x[3:5]*1.16),np.full(len(a),.125)]
    if fixed_glass:
        low[2:4]=high[2:4]=x[3:5]
    C=np.vstack(((half-ripple*mean)*D,(-half-ripple*mean)*D))
    C=np.column_stack((np.zeros((len(C),4)),C))
    trust=1.
    best=np.inf
    out=None
    for it in range(steps):
        val,mat=evaluate(u,True)
        feasible=np.max(C@u)<=ripple+1.e-8
        if feasible and val<best:
            best=val
            out=u.copy()
            if best<target*stop:
                break
            trust=min(1.,1.35*trust)
        elif it and out is not None:
            u=out.copy()
            trust*=.45
            if trust<.003:break
            val,mat=evaluate(u,True)
        A=np.vstack((np.column_stack((mat[:,:-1]*step,-np.ones(len(mat)))),
                     np.column_stack((C*step,np.zeros(len(C))))))
        rhs=np.r_[-mat[:,-1],ripple-C@u]
        radius=trust if feasible or out is not None else 8.
        lo=np.maximum(-radius,(low-u)/step)
        hi=np.minimum(radius,(high-u)/step)
        sol=linprog(np.r_[np.zeros(len(u)),1.],A_ub=A,b_ub=rhs,
            bounds=list(zip(lo,hi))+[(0,None)],method='highs')
        if not sol.success: break
        u+=sol.x[:-1]*step
    if out is None:
        return None
    a=out[4:].copy()
    g=x.copy()
    g[3:5]=out[2:4]
    g[6:8]=(g[6:8]+a[0]+.5)%1-.5
    return best,g,out[:2]*pitch,a[1:order+1],a[order+1:]
