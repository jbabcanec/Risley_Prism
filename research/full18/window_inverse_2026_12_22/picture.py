"""Discover a finite window from stroke geometry. Check every foreground center.

Ridge extraction is for initialization only. The two directions of the
final Hausdorff proof always refer to the original thresholded image.
"""
from itertools import permutations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from skimage.morphology import skeletonize
from . import inverse, propose as fit
from .inverse import number


def _ridges(p,meta):
    pitch=number(meta["mm_per_pixel"])
    ox,oy=map(number,meta["origin_px"])
    j,i=np.asarray([(int(ox+x/pitch),int(oy-y/pitch)) for x,y in p]).T
    mask=np.zeros((i.max()+3,j.max()+3),bool)
    mask[i,j]=True
    u,v=np.where(skeletonize(mask))
    # Smooth only the proposed centerline. Subpixel coordinates are
    # normalized first moments of a local Gaussian window on original ink.
    def smooth(z):
        return gaussian_filter(z.astype(float),1.5,mode="constant")[u,v]
    mass=smooth(mask)
    x=smooth(mask*np.arange(mask.shape[1])[None,:])/mass
    y=smooth(mask*np.arange(mask.shape[0])[:,None])/mass
    return np.column_stack((x-float(ox),float(oy)-y))*float(pitch)


def _discover(p,e,meta,lower,cap,width):
    raw=np.asarray(p,float)
    tree=cKDTree(raw)
    thinned=_ridges(p,meta)
    if len(thinned)<4:
        return None
    scale=np.linalg.norm(thinned-thinned.mean(axis=0),axis=1).max()
    for k,seeds in fit._seeds(thinned,cap,width):
        if k<lower:
            continue
        choices=[]
        for score,y,t,f,c in seeds:
            if score>max(.22*scale,2*float(e)):
                continue
            for order in permutations(range(k)):
                x=fit._layout(f,c,order)
                _,u,o=fit._fit(y,t,x,k,float(e))
                if u is None:
                    continue
                b=np.array([o.real,o.imag])
                merit,v=fit._score(u,b,raw,tree,float(e))
                if merit<=1.2*float(e):
                    choices.append((merit,v,b))
                if merit<.75*float(e):
                    break
        for _,u,b in sorted(choices,key=lambda z:z[0]):
            d=fit._proof(p,e,u,list(map(number,b)))
            if d is not None:
                return dict(d,kind="continuous_v1")


def recover(path,*,mm_per_pixel=None,eps=None,threshold=None,cap=8,width=2):
    pts,e,meta=inverse.input_data(Path(path),eps,mm_per_pixel,threshold)
    if meta is None:
        raise ValueError("expected a picture")
    p,e,h=inverse._setup(pts,e)
    d=inverse.recover(p,e,discover=False)
    if d["status"]=="UNKNOWN":
        lo=d["lower_count"]
        w=_discover(p,e,meta,lo,cap,width)
        if w:
            d=inverse._result(h,lo,d["exclusion"],w)
    if (d["witness"] or d["exclusion"]) and not inverse.verify(p,e,d):
        raise ArithmeticError("bad image receipt")
    return dict(result=d,image=meta)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("--eps",help="error in mm, default three pixels")
    ap.add_argument("--mm-per-pixel")
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--output",type=Path)
    a=ap.parse_args()
    ans=recover(a.path,eps=a.eps,mm_per_pixel=a.mm_per_pixel,threshold=a.threshold)
    if a.output:
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(ans,f,indent=2)
        print({k:ans["result"][k] for k in ("status","lower_count","upper_count")})
    else:
        print(json.dumps(ans,indent=2))
