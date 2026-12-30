"""Clock-free stroke proposals. Every feasibility test must still use every pixel.

The public calls use calibrated coordinates in millimetres. Only the pixel
pitch enters the proposal. No source image labels, intensities, order or
times are used. Neighbourhoods and residuals below are spatial.
"""
import numpy as np
from scipy.ndimage import convolve,gaussian_filter
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from research.full18.geometric_inverse_2026_12_22 import free
from research.full18.geometric_inverse_2026_12_22.landmarks import snell,xy,zz
from research.full18.window_inverse_2026_12_22.inverse import number


def _data(points,meta):
    pitch=float(number(meta["mm_per_pixel"]))
    y=np.unique(np.asarray(list(points),float),axis=0)
    if not np.isfinite(pitch) or pitch<=0 or y.ndim!=2 or y.shape[1]!=2 or not np.isfinite(y).all():
        raise ValueError("need calibrated pixels and positive finite pitch")
    return y,pitch


def _tip(start,tree,width):
    """Robust graph jet of the ink inside a one-sided neighbourhood.

    Test for a single strand, with no requirement to identify successors.
    The spatial support estimates a round cap. Fit the graph intercept
    and slope on that section, retaining quadratic bending as a nuisance.
    """
    r=np.clip(6*width,9,20)
    pts=zz(tree.data[tree.query_ball_point((start.real,start.imag),r)])-start
    core=pts[abs(pts)<r*.6]
    if len(core)<6 or len(pts)<10:
        return None
    v=core.mean()
    if abs(v)<r*.09:
        return None
    axis=v/abs(v)
    q=pts/axis
    low=np.min(q.real)
    cap=low+max(0.,.5*width-.3)
    t=q.real-cap
    X=np.column_stack((np.ones(len(t)),t/r,(t/r)**2))
    w=np.ones(len(t))
    for _ in range(4):
        a,b,c=np.linalg.lstsq(X*w[:,None],q.imag*w,rcond=1.e-7)[0]
        d=q.imag-a-b*t/r-c*(t/r)**2
        w=1/np.maximum(1.,abs(d)/(.6*width))
    if t.max()<r*.54 or abs(b)>r*.72 or abs(a)>width:
        return None
    # An endpoint needs a narrow, one-sided support at both scales.
    loss=np.mean(np.minimum((d/width)**2,1.5))+.05*abs(c/r)+.10*abs(cap)/r
    center=start+axis*complex(cap,a)
    return loss,center,axis*np.exp(1j*np.arctan(b/r)),c/(r*r)


def guide(points,meta):
    """Subpixel positions along the medial part of an unordered stroke."""
    y,pitch=_data(points,meta)
    if len(y)<12:
        return y
    p=y/pitch
    # Work on a translated integer lattice, including half-pixel origins.
    origin=p.min(axis=0)-6
    grid=np.rint(p-origin).astype(int)
    shape=grid.max(axis=0)+7
    if np.max(abs(p-origin-grid))>1.e-5 or int(shape[0])*int(shape[1])>16_000_000:
        return y
    mask=np.zeros(tuple(shape),bool)
    mask[tuple(grid.T)]=True
    skel=skeletonize(mask)
    loc=np.where(skel)
    if len(loc[0])<10:
        return y
    deg=convolve(skel.astype(np.int16),np.ones((3,3),np.int16),mode='constant')[loc]-1
    z=zz(np.column_stack(loc)+origin)
    tree=cKDTree(p)
    # Local thickness from area per unit projected length in thin strips.
    width=np.clip(6/np.median(tree.query(xy(z),k=12)[0][:,-1]),1.5,4.)
    sigma=max(1.45,width*.68)
    raster=mask.astype(float)
    def g(i,j):
        return gaussian_filter(raster,sigma,order=(i,j),mode="constant")[loc]
    m=g(0,0)
    # Gaussian first moment moves toward the center. Preserve the spacing
    # of the skeleton along the tangent to avoid artificial tip shrinkage.
    dz=(g(1,0)+1j*g(0,1))*sigma**2/m
    h=g(2,0)-g(0,2)+2j*g(1,1)
    normal=(dz-np.exp(1j*np.angle(h))*dz.conj())*.5
    out=z+normal+.25*(dz-normal)
    tips=[]
    for s in z[deg==1]:
        fit=_tip(s,tree,width)
        if fit is not None:
            tips.append(fit)
    chosen=[]
    for loss,a,t,c in sorted(tips,key=lambda q:q[0]):
        if loss>.235:
            break
        if all(abs(a-b)>5*width for b in chosen):
            # Replace the noisy end of this ridge by its fitted local
            # graph. These are proposal points only, never observations.
            d=width*np.array([0.,.58,1.,1.43,1.87])
            out=np.r_[out[abs(out-a)>2.1*width],a+t*(d+1j*c*d*d)]
            chosen.append(a)
            if len(chosen)==2:
                break
    ridge=np.unique(xy(out)*pitch,axis=0)
    if len(ridge)<15:
        return ridge
    # One normal-only correction in the point cloud. Anisotropy reduces
    # its influence where there is more than one tangent, as at crossings.
    z=zz(ridge)
    idx=cKDTree(ridge).query(ridge,k=15)[1]
    v=(z[idx]-z[:,None])/pitch
    w=np.exp(-abs(v)**2/8)
    h=(v*v*w).sum(axis=1)
    anis=abs(h)/np.maximum(1.e-12,(abs(v)**2*w).sum(axis=1))
    dz=(v*w).sum(axis=1)/w.sum(axis=1)
    normal=(dz-np.exp(1j*np.angle(h))*dz.conj())*.5
    move=normal*np.sqrt(anis)
    return xy(z+pitch*move*np.minimum(1,.7/np.maximum(abs(move),1.e-8)))



def _project(z,obs):
    """Closest projections on model edges near the ink, including crossings."""
    # Candidate edges about several vertices protect against the wrong
    # choice of branch near a self-intersection. This remains a proposal.
    _,j=cKDTree(xy(z)).query(xy(obs),k=3)
    i=np.vstack((j.T,j.T-1)).clip(0,len(z)-2)
    p=z[i]
    v=z[i+1]-p
    u=((obs-p)*v.conj()).real/np.maximum(1.e-28,abs(v)**2)
    u=np.clip(u,0.,1.)
    d=p+u*v-obs
    pick=abs(d).argmin(axis=0),np.arange(len(obs))
    return i[pick],u[pick],d[pick]


def _system(x,offset,pitch,tree,obs,idx,n):
    """Two directed sets of residuals. Eliminate tangential reparameterization."""
    out,ok,J,*_=snell._rays(x,np.linspace(0.,1.,n),True)
    if not ok.all() or not np.isfinite(J).all():
        return None
    z=(zz(out)+offset)/pitch
    v=zz(J[:,:,6:9]@x[:3])
    G=(J[:,0,idx]+1j*J[:,1,idx])/pitch
    dc=G.mean(axis=0)
    G=np.column_stack((np.ones(n),np.full(n,1j),G-dc))
    near=tree.query(xy(z))[1]
    i,u,d=_project(z,obs)
    dis=np.r_[z-obs[near],d]
    loc=np.r_[np.arange(n),i+u]
    tg=np.r_[v,v[i]*(1-u)+u*v[i+1]]
    normal=1j*tg/np.maximum(abs(tg),1.e-12)
    locked=(loc==0)|(loc==n-1)|(abs(tg)<1.e-7*abs(tg).max())
    normal[locked]=dis[locked]/np.maximum(abs(dis[locked]),1.e-12)
    D=np.vstack((G,G[i]+u[:,None]*(G[i+1]-G[i])))
    return (float(abs(dis).max()),(dis*normal.conj()).real,
            (D*normal.conj()[:,None]).real,dc)


def _update(d,A,trust,n,hard):
    """Damped least squares, followed by a local epigraph exchange method."""
    from scipy.optimize import minimize
    scale=np.sqrt(np.mean(A*A,axis=0))+1./trust
    G=A/scale
    mag=max(1.,abs(d).max())
    prior=(mag/(trust*scale))**2
    w=np.r_[np.full(n,.32/n),np.full(len(d)-n,1/(len(d)-n))]
    if not hard:
        h=np.linalg.solve((G.T*w)@G+np.diag(.0003+.065*prior),-(G.T@(w*d)))
    else:
        # Start from the active extrema. Enlarge the quadratic program if a
        # competing extremum is worse at the trial update. Opposite signs
        # enforce absolute normal distances without deciding the side.
        active=np.argsort(abs(d))[-48:]
        reg=.003+.9*prior
        b=np.zeros(G.shape[1]+1)
        b[-1]=mag
        def merit(h):
            return h[-1]+.5*(reg*h[:-1])@h[:-1]/mag
        def grad(h):
            return np.r_[reg*h[:-1]/mag,1.]
        for _ in range(4):
            B=np.column_stack((np.vstack((G[active],-G[active])),np.ones(len(active)*2)))
            t=np.r_[d[active],-d[active]]
            ans=minimize(merit,b,jac=grad,method="SLSQP",
                         constraints={"type":"ineq","fun":lambda v:B@v+t,"jac":lambda v:B},
                         options={"ftol":1.e-6,"maxiter":25})
            b=ans.x
            if not np.isfinite(b).all():
                return np.zeros(len(scale))
            er=abs(d+G@b[:-1])
            if er.max()<=b[-1]+.005:
                break
            active=np.union1d(active,np.argsort(er)[-24:])
            b[-1]=er.max()
        h=b[:-1]
    step=h/scale
    return step/max(1.,np.max(abs(step)/trust))


def _polish(pitch,a,tree):
    x=np.asarray(a["x"],float)
    off=complex(*a["shift"])
    obs=zz(tree.data)
    active=np.flatnonzero((x[3:6]>0)&(x[9:12]>1))
    if not len(active):
        return None
    idx=[12,13,16,17]+[j+i for j in (0,3,6,9) for i in active]+[14,15]
    r=np.ptp(tree.data,axis=0).max()/2
    trust=np.r_[.09*r,.09*r,18.,3.,1.,1.,np.repeat([.12,.045,.075,.06],len(active)),.008,.008]
    n=int(np.clip(max(abs(x[:3]))*210,501,3001))
    best=(np.inf,None,None)
    for it in range(16):
        sys=_system(x,off,pitch,tree,obs,idx,n)
        if sys is None:
            break
        loss,d,A,dc=sys
        if loss<best[0]:
            best=loss,x,off
        if it==15 or loss>max(20.,.32*r):
            break
        hard=it>=6
        if it==6:
            # Restart from the closest valid stencil, including the input.
            if loss>best[0]:
                _,x,off=best
                loss,d,A,dc=_system(x,off,pitch,tree,obs,idx,n)
        h=_update(d,A,trust,n,hard)
        if hard and np.max(abs(h)/trust)<1.e-5:
            break
        if hard and loss>best[0]*1.05:
            trust*=.55
        trial=x.copy()
        trial[idx]+=h[2:]
        trial[3+active]=np.clip(trial[3+active],1.e-7,.324)
        trial[9+active]=np.clip(trial[9+active],1.001,1.55)
        trial[12:]=np.clip(trial[12:],[20,.5,-.034,-.034,-5,-5],[200,15,.034,.034,5,5])
        off+=pitch*(complex(*h[:2])-dc@(trial[idx]-x[idx]))
        trial[6:9]=(trial[6:9]+.5)%1-.5
        x=trial
    return best[1:]


def refine(points,meta,candidates):
    """Try to improve each candidate, preserving original keys and direction.

    Scores are proposal rankings in mm. Run free.certify on the original
    observations to establish the existence of any threshold fit.
    """
    out=dict(candidates)
    if not out:
        return out
    y,pitch=_data(points,meta)
    if len(y)<10:
        return out
    tree=cKDTree(y/pitch)
    full=cKDTree(y)
    for k,a in candidates.items():
        try:
            polished=_polish(pitch,a,tree)
            if polished is None or polished[0] is None:
                continue
            row=free.evaluate(*polished,y,full)
            if row is not None and row["score"]<a["score"]:
                out[k]=row
        except (ArithmeticError,ValueError,np.linalg.LinAlgError):
            continue
    return out
