"""Free-window fitting in the geometry of an unordered point set.

The only independent coordinate used to generate rays is position along a
candidate straight phase line. No observation is assigned a sample time,
successor, speed, or position in an ordered traversal.
"""
import numpy as np
from itertools import permutations
from scipy.spatial import cKDTree
from .landmarks import xy,zz,sample,TAU,snell,seeds,circle
from research.full18.window_inverse_2026_12_22 import inverse
from fractions import Fraction as Q


def design(k,f,c,order):
    a=np.zeros(18)
    i=list(order)
    a[:k]=f[i]
    a[6:6+k]=np.angle(c[i])/TAU
    a[9:12]=1.
    a[9:9+k]=1.5
    a[12]=np.clip(max(abs(c))/.055,75,195)
    a[13]=9
    arm=a[12]+9*(2-np.arange(k))+np.array([sum(3/a[10+j:12]) for j in range(k)])
    a[3:3+k]=np.clip(2*abs(c[i])/arm,1.e-6,.32)
    return a


def _nearest(z,obs):
    _,i=cKDTree(xy(z)).query(xy(obs))
    a=np.maximum(0,np.minimum(np.stack((i-1,i)),len(z)-2))
    v=z[a+1]-z[a]
    t=(((obs-z[a])*v.conj()).real/np.maximum(1.e-25,abs(v)**2)).clip(0.,1.)
    dif=z[a]+t*v-obs
    j=abs(dif).argmin(axis=0),np.arange(len(obs))
    return a[j],t[j],dif[j]


def _step(z,vel,J,tree,obs,trust,r,hard,ends=None):
    """Project the free closest point off the derivative at a regular edge."""
    i,u,rev=_nearest(z,obs)
    n=len(z)
    j=tree.query(xy(z))[1]
    dis=np.r_[z-zz(tree.data[j]),rev]
    tang=np.r_[vel,vel[i]+u*(vel[i+1]-vel[i])]
    norm=1j*tang/np.maximum(abs(tang),1.e-14)
    D=np.vstack((J,J[i]+u[:,None]*(J[i+1]-J[i])))
    near=np.r_[np.arange(n),i+u]
    use=(near<1.e-7)|(near>n-1-1.e-7)|(abs(tang)<1.e-8*abs(tang).max())
    norm[use]=dis[use]/np.maximum(abs(dis[use]),1.e-14)
    A=(D*norm.conj()[:,None]).real
    d=(dis*norm.conj()).real
    mag=abs(dis)
    val=(np.mean(mag[:n]**2)+np.mean(mag[n:]**2))**.5+.6*mag.max()
    w=np.where(np.arange(len(d))<n,1.,n/len(obs))
    if hard:
        w*=.004+(mag/max(mag.max(),1.e-10))**6
    if ends is not None:
        dif=z[[0,-1]]-ends
        A=np.vstack((A,J[[0,-1]].real,J[[0,-1]].imag))
        d=np.r_[d,dif.real,dif.imag]
        w=np.r_[w,np.full(4,n*.045)]
    wt=(w/w.mean())**.5
    M=A*wt[:,None]
    b=d*wt
    size=np.linalg.norm(M,axis=0)+1.e-12
    M=M/size
    reg=.00025+(.30*np.linalg.norm(b)/(size*trust))**2
    delta=np.linalg.solve(M.T@M+np.diag(reg),M.T@b)/size
    return val,delta/max(1.,np.max(abs(delta)/trust))


def _paraxial(f,c,o,r,tree,obs,steps):
    k=len(f)
    t=np.linspace(0,1,421)
    # Coefficients at fixed central phases. This is a model gauge only.
    v=np.r_[o,c*np.exp(.5j*TAU*f)]
    targets=np.array([o+c.sum(),o+np.exp(1j*TAU*f)@c])
    trust=np.r_[np.ones(2*(k+1))*.18*r,np.ones(k)*.18]
    best=(np.inf,None,None,None)
    for it in range(steps):
        B=np.exp(1j*TAU*(t-.5)[:,None]*f)
        G=np.column_stack((np.ones(len(t)),B))
        z=G@v
        D=np.column_stack((G,1j*G,1j*TAU*(t-.5)[:,None]*B*v[1:]))
        vel=B@(1j*TAU*f*v[1:])
        score,h=_step(z,vel,D,tree,obs,trust,r,False,targets if it<steps//2 else None)
        if score<best[0]:
            best=score,f,v[1:]*np.exp(-.5j*TAU*f),v[0]
        v=v-h[:k+1]-1j*h[k+1:2*k+2]
        f=f-h[2*k+2:]
    return best


def refine(x,shift,tree,obs,r,steps=22):
    """Open exact Snell, all signed total turns and two translation columns."""
    k=sum(x[3:6]>0)
    idx=[12,13,16,17]+[j+i for j in (0,3,6,9) for i in range(k)]+[14,15]
    trust=np.r_[.10*r,.10*r,25,3,1,1,np.repeat([.14,.05,.10,.065],k),.01,.01]
    zmax=max(abs(x[:3]))
    n=max(531,int(125*zmax))
    t=np.linspace(0,1,n)
    best=(np.inf,None,None)
    for it in range(steps):
        out,valid,J,*_=snell._rays(x,t,True)
        if not valid.all():
            break
        z=zz(out)+shift
        vel=zz(J[:,:,6:9]@x[:3])
        a=J[:,0,idx]+1j*J[:,1,idx]
        center=a.mean(axis=0)
        D=np.column_stack((np.ones(n),np.full(n,1j),a-center))
        score,h=_step(z,vel,D,tree,obs,trust,r,it>=steps*.65)
        if score<best[0]:
            best=score,x,shift
        u=x.copy()
        u[idx]-=h[2:]
        u[3:3+k]=np.clip(u[3:3+k],1.e-7,.324)
        u[9:9+k]=np.clip(u[9:9+k],1.001,1.55)
        u[12:]=np.clip(u[12:],[20,.5,-.034,-.034,-5,-5],[200,15,.034,.034,5,5])
        shift-=complex(*h[:2])+center@(u[idx]-x[idx])
        u[6:9]=(u[6:9]+.5)%1-.5
        x=u
    return best


def evaluate(x,shift,y,tree):
    n=max(5001,int(1500*max(abs(x[:3]))))
    out=snell.forward(x,np.linspace(0,1,n))+[shift.real,shift.imag]
    if not np.isfinite(out).all():
        return None
    a=tree.query(out)[0].max()
    b=abs(_nearest(zz(out),zz(y))[-1]).max()
    return dict(x=x.tolist(),shift=[float(shift.real),float(shift.imag)],score=float(max(a,b)))


def recover(points,eps,*,counts=(1,2,3),cap=5,detail=5,width=12,ridge=None):
    """Search only. eps never licenses a numerical acceptance."""
    y=np.unique(np.asarray(list(points),float),axis=0)
    if len(y)<10 or float(eps)<0:
        raise ValueError("at least ten positions and nonnegative error expected")
    guide=y if ridge is None else np.unique(np.asarray(ridge,float),axis=0)
    tree=cKDTree(y)
    obs=zz(sample(y,700))
    r=np.ptp(y,axis=0).max()/2
    out={}
    for k in counts:
        if k==1:
            simple=[(0,*circle(guide))]
        else:
            pool=seeds(guide,k,cap=cap,detail=detail,keep=width*3)
            simple=[_paraxial(f,c,o,r,tree,obs,15) for _,f,c,o in pool[:width]]
        trials=[]
        for _,f,c,o in sorted(simple,key=lambda a:a[0])[:3]:
            if f is None:
                continue
            for order in permutations(range(k)):
                x=design(k,f,c,order)
                h,u,b=refine(x,o,tree,obs,r,steps=16)
                if u is not None:
                    trials.append((h,u,b))
        checked=[]
        for h,x,b in sorted(trials,key=lambda a:a[0])[:3]:
            d=evaluate(x,b,y,tree)
            if d:
                checked.append(d)
        if checked:
            out[k]=min(checked,key=lambda a:a["score"])
    return out


def certify(points,eps,answers):
    """Use the same strict optical verifier and no gap on the original data."""
    p,e,h=inverse._setup(points,eps)
    lo,no=inverse._obstructions(p,e)
    if lo==4:
        return inverse._result(h,lo,no,None)
    w=None
    if lo==1:
        w=inverse.extent.stationary(p,e)
    for k,a in sorted(answers.items(),key=lambda q:int(q[0])):
        if w is not None:
            break
        if int(k)<lo:
            continue
        x=list(map(inverse.number,a["x"]))
        duration=Q(max(1,int(np.ceil(max(map(abs,x[:3]))*Q(2,7)))))
        x[:3]=[v/duration for v in x[:3]]
        shift=tuple(map(inverse.number,a["shift"]))
        local=[(u-shift[0],v-shift[1]) for u,v in p]
        if a["score"]>float(e)*1.3+1.e-6:
            continue
        z=inverse.window.certify(local,e,x,duration)
        if z:
            w=dict(kind="continuous_v1",count=inverse.solve._active(x),settings=list(map(str,x)),
                   duration_s=str(duration),translation_mm=list(map(str,shift)),proof=z,
                   upper_mm=z["upper_mm"],status="FEASIBLE")
    d=inverse._result(h,lo,no,w)
    if (w or no) and not inverse.verify(p,e,d):
        raise ArithmeticError("bad evidence")
    return d
