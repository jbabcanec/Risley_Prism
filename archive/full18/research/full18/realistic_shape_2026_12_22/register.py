"""Post-test translation registration. No altered files in the frozen solver."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
from fractions import Fraction as Q
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image
from scipy.ndimage import convolve
from scipy.spatial import cKDTree
from research.full18.blind_shape_2026_12_22 import recover, propose as f, verify_curve
from research.full18.blind_shape_2026_12_22.recover import FIELDS

HERE=Path(__file__).resolve().parent


def observe(path,drop_single=False):
    # Declare any isolated-pixel rejection explicitly. Re-estimate the
    # luminance threshold only on the surviving pixels.
    with Image.open(path) as im:
        bg=Image.new("RGBA",im.size,"white")
        bg.alpha_composite(im.convert("RGBA"))
        im=np.asarray(bg.convert("L"),int)
    border=np.median(np.r_[im[0],im[-1],im[:,0],im[:,-1]])
    d=abs(im-border)
    cut=max(1,round(.5*d.max()))
    raw=d>=cut
    omit=np.zeros_like(raw)
    if drop_single:
        omit=raw & (convolve(raw.astype(int),np.ones((3,3),int),mode="constant")==1)
        d[omit]=0
        cut=max(1,round(.5*d.max()))
    mask=d>=cut
    i,j=np.nonzero(mask)
    if len(i)<4:
        raise ValueError("insufficient foreground")
    return np.column_stack((j,-i)),dict(threshold=int(cut),raw=int(raw.sum()),
        retained=int(mask.sum()),omitted_xy=np.column_stack(np.where(omit)[::-1]).tolist(),
        added=int((mask&~raw).sum()))


def fit(x,y,center,n,steps=16):
    """Eliminate tangential velocity. Translation affects both axes directly."""
    tree=cKDTree(y)
    r=np.linalg.norm(y-center,axis=1).max()
    thin=f._cloud(y,r)
    ids=list(range(3,3+n))+list(range(6,6+n))
    t=np.arange(1350)*f.PERIOD/1350
    best=(np.inf,x,center)
    for _ in range(steps):
        pos,valid,J,*_=f.snell._rays(x,t,True)
        if not valid.all():
            break
        vel=f._complex(J[:,:,6:9]@x[:3])
        ii,d,u,score=f._residual(f._complex(pos+center),vel,y,tree,thin)
        if score<best[0]:
            best=score,x,center
        A=(J[:,0,ids]+1j*J[:,1,ids])[ii]
        A=np.column_stack([(A*u.conj()[:,None]).real,u.real,u.imag])
        scale=np.linalg.norm(A,axis=0)+1.e-12
        A=A/scale
        delta=np.linalg.solve(A.T@A+.001*np.eye(A.shape[1]),A.T@d)/scale
        if np.linalg.norm(delta)<1e-6:
            break
        x=x.copy()
        x[ids]-=delta[:-2]
        center=center-delta[-2:]
        x[3:3+n]=np.clip(x[3:3+n],1.e-7,.324)
        x[6:6+n]=(x[6:6+n]+.5)%1-.5
    return best


def suggest(points,eps,cap):
    """Use only the foreground and tolerances in pixel units."""
    y=np.asarray(points,float)
    mean=y.mean(axis=0)
    local=y-mean
    uv=np.linalg.lstsq(np.column_stack([2*local,np.ones(len(y))]),
                       np.sum(local**2,axis=1),rcond=None)[0][:2]
    rad=np.linalg.norm(local-uv,axis=1)
    scale=6/np.linalg.norm(local,axis=1).max()
    if np.ptp(rad)<=float(eps)*3:
        x=f._circle((local-uv)*scale)
        if x is not None:
            yield x,mean+uv,scale
    tree=cKDTree(local*scale)
    e=float(eps)*scale
    shift=np.zeros(2)
    for n in (2,3,3):
        choices=[]
        for x in f.candidates(local*scale-shift,n,1.9*e,cap=cap if n==2 else min(cap,5),width=4):
            _,xx,b=fit(x,local*scale,shift,n)
            val=f.snell.forward(xx,np.arange(8192)*f.PERIOD/8192)+b
            if np.isfinite(val).all():
                ds=max(cKDTree(val).query(local*scale)[0].max(),tree.query(val)[0].max())
                choices.append((ds,xx,b))
        for ds,xx,b in sorted(choices,key=lambda a:a[0]):
            if ds<1.25*e:
                yield xx,mean+b/scale,scale
        # When a three-tone seed moves the center, recompute the phase
        # and amplitude grid about that estimate once, then refine again.
        if n==3:
            if not choices:
                break
            shift=min(choices,key=lambda a:a[0])[2]
            if np.linalg.norm(shift)<e/3:
                break


def transform(pts,c,s):
    return [((int(x)-c[0])*s,(int(y)+c[1])*s) for x,y in pts]


def solve(path,eps=3,*,drop_single=False,cap=5):
    pts,info=observe(path,drop_single)
    for x,center,scale in suggest(pts,eps,cap):
        s=Q(round(1.e8*scale),10**8)
        c=[Q(round(1000*v),1000) for v in (center[0],-center[1])]
        y=transform(pts,c,s)
        v=[recover.number(q) for q in x]
        proof=verify_curve.certify(y,s*Q(eps),v,f.PERIOD)
        if proof:
            return dict(status="DESIGN",source=info,origin_xy_px=list(map(str,c)),
                       scale=str(s),eps_px=str(eps),drop_single=drop_single,
                       hardware=dict(zip(FIELDS,map(str,v))),path=proof,period=f.PERIOD)
    return dict(status="UNKNOWN",source=info,eps_px=str(eps),drop_single=drop_single)


def verify(path,d):
    pts,info=observe(path,d["drop_single"])
    if d["source"]!=info or d["status"]!="DESIGN":
        return False
    c=list(map(Q,d["origin_xy_px"]))
    s=Q(d["scale"])
    x=[Q(d["hardware"][k]) for k in FIELDS]
    return s>0 and not any(x[14:]) and verify_curve.verify(
        transform(pts,c,s),s*Q(d["eps_px"]),x,d["period"],d["path"])


def summary(d):
    if d["status"]!="DESIGN":
        return dict(status=d["status"])
    return dict(status="DESIGN",turns=d["path"]["turns"],
        center=list(map(lambda v:float(Q(v)),d["origin_xy_px"])),
        maximum_px=float(Q(d["path"]["upper_mm"])/Q(d["scale"])))


def run(create):
    folder=HERE/"registration"
    if create:
        folder.mkdir()
    for group,paths,drop in [
        ("shift",sorted((HERE/"camera/frozen").glob("*_shift.png")),False),
        ("defect",sorted((HERE/"camera/frozen").glob("*_defect.png")),True),
        ("stock",[HERE/"stock/runs"/f"p{i:02d}.png" for i in (1,5,9,13)],False)]:
        if len(paths)!=(4 if group=="stock" else 6):
            raise RuntimeError("incomplete input files")
        for p in paths:
            out=folder/(p.stem+".json")
            if create:
                d=solve(p,drop_single=drop)
                with out.open("x",encoding="utf-8") as h:
                    json.dump(d,h,indent=1)
            else:
                d=json.loads(out.read_text())
            if d["status"]=="DESIGN" and not verify(p,d):
                raise ArithmeticError("replay failed")
            print(p.name,summary(d),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("picture",type=Path,nargs="?")
    a.add_argument("--create",action="store_true",help="run separate registration battery")
    a.add_argument("--drop-single",action="store_true",help="ignore isolated bright/dark detections")
    a.add_argument("--eps",default="3",help="Euclidean pixel tolerance")
    a.add_argument("--output",type=Path)
    opts=a.parse_args()
    if opts.picture:
        d=solve(opts.picture,Q(opts.eps),drop_single=opts.drop_single)
        if d["status"]=="DESIGN" and not verify(opts.picture,d):
            raise ArithmeticError("replay failed")
        if opts.output:
            with opts.output.open("x",encoding="utf-8") as h:
                json.dump(d,h,indent=1)
            print(summary(d))
        else:
            print(json.dumps(d,indent=1))
    else:
        run(opts.create)
