"""Fit the whole continuous two-prism optical trace with bounded motor ripple.

The independent variable is a normalized cycle, not a recovered timestamp.
The slower motor turns through mean*t + phase + sum_h(C_h*cos(2*pi*h*t)
+ S_h*sin(2*pi*h*t)).  The faster motor is uniform. A simultaneous time
change leaves the observed set unchanged. Rates here describe one choice of
clock. All checks in this file are sampled proposal scores only.
"""
import replay as r
from replay import np, fit, Q, require
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from pathlib import Path

TAU = 2*np.pi

def basis(t, harmonics, derivative=False):
    freq = TAU*np.arange(1,harmonics+1)
    w = np.outer(t,freq)
    trig = ((-freq*np.sin(w),freq*np.cos(w)) if derivative else
            (np.cos(w),np.sin(w)))
    return np.stack(trig,axis=2).reshape(len(t),2*harmonics)

def matrices(x,coeff):
    """Convert H by 2 [cos,sin] to two motor rows, sine first."""
    j = int(np.argmin(abs(np.array(x[:2],float))))
    A = np.zeros((2,len(coeff)))
    B = A.copy()
    B[j], A[j] = np.asarray(coeff,float).T
    return A.tolist(), B.tolist()

def rays(x, shift, coeff, t, B=None, ids=()):
    j = int(np.argmin(abs(x[:2])))
    if B is None:
        B = basis(t,len(coeff))
    p = list(x)
    p[6+j] = x[6+j]+B@coeff.ravel()
    y,valid,J,*_ = fit._rays(p,t,bool(ids))
    require(valid.all(), "invalid ray")
    path = y[:,0]+shift[0]+1j*(y[:,1]+shift[1])
    if not ids:
        return path
    J = J[:,0,:]+1j*J[:,1,:]
    U = np.column_stack((J[:,ids],J[:,6+j,None]*B))
    # Center position derivatives before solving for registration.
    means = U.mean(axis=0)
    return path, np.column_stack([np.ones(len(t)), np.full(len(t),1j), U-means]), means

def xy(z):
    return np.column_stack([z.real,z.imag])

def constraints(path, A, y, tree, bins, cutoff, forward_weight):
    n = len(path)
    z = xy(path)
    residual = path-y[tree.query(z)[1]]
    ii = cKDTree(z).query(xy(y))[1]
    a = np.stack(((ii-1)%n,ii))
    b = (a+1)%n
    v = path[b]-path[a]
    delta = path[a]-y
    u = np.clip(-(delta*v.conj()).real/np.maximum(abs(v)**2,1.e-24),0,1)
    d = delta+u*v
    sel = abs(d).argmin(axis=0), np.arange(len(y))
    i,j,s,rev = a[sel],b[sel],u[sel],d[sel]
    hm = [abs(residual).max(), abs(rev).max()]
    stack = []
    for weight, err, start, end, frac in ((forward_weight,residual,np.arange(n),np.arange(n),np.zeros(n)),
                                     (1.,rev,i,j,s)):
        unit = err/np.maximum(abs(err),1.e-15)
        vt = path[(start+1)%n]-path[(start-1)%n]
        group = (start*bins//n)*2+((vt.conj()*unit).imag>0)
        high = np.full(2*bins,-1.)
        np.maximum.at(high,group,abs(err))
        pp = np.where(abs(err)>=high[group])[0]
        p = pp[np.argsort(-abs(err[pp]))[:cutoff]]
        D = A[start[p]]+frac[p,None]*(A[end[p]]-A[start[p]])
        stack.append(np.column_stack(((D*unit[p,None].conj()).real,abs(err[p])))*weight)
    c = np.vstack(stack)
    return hm, c[:,:-1], c[:,-1]

def pulse(harmonics, center, amplitude):
    """Return [cos,sin] coefficients of one shifted phase pulse in turns.

    With M=harmonics+1 these are the coefficients of
    -amplitude * ((sin(M*pi*u)/(M*sin(pi*u)))**2 - 1/M)
    for u=t-center, continued at integers. The mean phase is explicit in x.
    """
    h=np.arange(1,harmonics+1)
    amp=-2*amplitude*(1-h/(harmonics+1))/(harmonics+1)
    angle=TAU*center*h
    return np.stack([amp*np.cos(angle),amp*np.sin(angle)],axis=1)


def _fitpulse(y,x0,b0,H,tc,init_amp,steps,maxrate,samples):
    """Sequential minimax search for two tangents, phases, shift and pulse."""
    x=x0.copy()
    b=b0.copy()
    t=np.arange(samples)/samples
    tree=cKDTree(y)
    h=np.arange(1,H+1)
    B=basis(t,H)
    R=basis(t,H,True)
    # Sampled trust bound only. The independent interval replay checks the
    # actual speed bound over the entire cycle.
    slow=int(np.argmin(abs(x[:2])))
    dmax=maxrate*abs(x[slow])/abs(R@pulse(H,0,1.).ravel()).max()
    d=np.clip(init_amp,-dmax,dmax)
    scale=np.array([.1,.1,.003,.003,.006,.006,.01,.01])
    ids=[3,4,6,7]
    ym=y[:,0]+1j*y[:,1]
    radius=1.
    best=np.inf
    for _ in range(steps):
        c=pulse(H,tc,d)
        amp_grad=pulse(H,tc,1.)
        tc_grad=np.stack([-c[:,1],c[:,0]],axis=1)*(TAU*h)[:,None]
        z,A,means=rays(x,b,c,t,B,ids)
        A[:,2:] += means
        D=np.column_stack([A[:,:6],A[:,6:]@tc_grad.ravel(),A[:,6:]@amp_grad.ravel()])
        mm,C,g=constraints(z,D,ym,tree,256,150,1.)
        val=max(mm)
        if val<best-1.e-9:
            best,bx,bb,btc,bd=val,x.copy(),b.copy(),tc,d
            radius=min(1.,radius*1.3)
        else:
            radius*=.5
            if radius<.002:
                break
            x,b,tc,d=bx.copy(),bb.copy(),btc,bd
            continue
        bounds=[(-radius,radius)]*7+[(max(-radius,(-dmax-d)/scale[-1]),
                                       min(radius,(dmax-d)/scale[-1]))]+[(0,None)]
        sol=linprog(np.r_[np.zeros(len(scale)),1.],
                    A_ub=np.column_stack([C*scale,-np.ones(len(g))]),
                    b_ub=-g,bounds=bounds,method='highs')
        if not sol.success:
            break
        step=sol.x[:-1]*scale
        x[ids]+=step[2:6]
        b+=step[:2]
        tc+=step[6]
        d=np.clip(d+step[7],-dmax,dmax)
    return best,bx,bb,btc,bd


def propose(pts, x, shift=(0,0), *, harmonics=6, maxrate=.33, steps=36, samples=4096):
    """Fit a single lag or lead initialized by geometry alone.

    The seed must contain two nonzero integer turn counts of unequal magnitude
    in the first two slots. Restrict the pulse sign only at initialization.
    Return a proposal in the format expected by clock_bounds.measure.
    """
    x=np.asarray(x,float)
    b=np.asarray(shift,float)
    y=np.asarray(pts,float)
    require(x.shape==(18,) and x[2]==0 and x[0]*x[1]!=0 and
            abs(x[0])!=abs(x[1]) and np.array_equal(x[:2],np.round(x[:2])),
            "need a complete cycle with two distinct nonzero speed magnitudes")
    require(0<maxrate<1 and 0<harmonics and steps>=1 and samples>2*harmonics,
            "invalid search parameters")
    t=np.arange(samples)/samples
    z=xy(rays(x,b,np.zeros((harmonics,2)),t))
    seed=cKDTree(y).query(z)[0].argmax()/samples
    fits=[_fitpulse(y,x,b,harmonics,seed,amp,steps,maxrate,samples)
          for amp in (.037,-.037)]
    best,xx,ss,tc,lag=min(fits,key=lambda s:s[0])
    A,B=matrices(xx,pulse(harmonics,tc,lag))
    return dict(x=xx.tolist(),shift=ss.tolist(),A=A,B=B,
                harmonics=harmonics,center_turns=float(tc),amplitude_turns=float(lag),
                seed_center=float(seed),sampled_max_mm=float(best),rate_search_cap=maxrate)


def replay_pulse():
    import clock_bounds
    # A saved demonstration. The fitting routine does not receive this ID.
    panel="D3"
    pts,meta=r.panels.source(panel)
    pitch=Q(meta["scale"])
    initial=r.read(r.HERE/"ratio_replay.json")["panels"][panel]["verified"]
    seed=np.array([float(Q(v)) for v in initial["turns_then_static"]])
    xy0=[float(Q(v)) for v in initial["shift"]]
    model=propose(pts,seed,xy0)
    score=clock_bounds.measure(pts,model["x"],model["shift"],model["A"],model["B"],tol=pitch/80)
    limit_sq=max(a*a+b*b for a,b in pts)/400
    lo,hi=map(Q,score["hausdorff_mm"])
    require(hi**2<=limit_sq, "no 5% certificate")
    require(all(s is None or (Q(s[0])>Q(2,3) and Q(s[1])<Q(4,3))
                for s in score["relative_speed"]), "speed check failed")
    px=r.outward(lo/pitch,hi/pitch)
    print(panel,"H px",px,"relative rates",score["relative_speed"],flush=True)
    return dict(**model,panel=panel,pitch=str(pitch),limit_squared=str(limit_sq),
                h_px=px,metric=score)


if __name__=="__main__":
    import argparse
    import json
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save",action="store_true")
    args=ap.parse_args()
    out=Path(__file__).with_name("pulse_clock.json")
    data=(json.dumps(replay_pulse(),indent=1,sort_keys=True,allow_nan=False)+"\n").encode()
    if args.save:
        with out.open("xb") as f:
            f.write(data)
    else:
        require(data==out.read_bytes(),"pulse replay mismatch")
