"""Aggregate component diagnostics. These fresh simulations are for development.

Truth enters the endpoint evaluation and deliberately perturbed starting
designs. This is not an end-to-end recovery rate. No archived records are
read or selected here. See sensor.md.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

from research.full18.window_inverse_2026_12_22 import inverse,picture
from research.full18.window_inverse_2026_12_22.camera_battery import _camera
from research.full18.geometric_inverse_2026_12_22 import free,landmarks
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
def fresh(nums,seed=58153):
    rng=np.random.default_rng(seed)
    with TemporaryDirectory() as d:
        path=Path(d)/"dev.png"
        for k in nums:
            ids=rng.choice(3,k,replace=False)
            x=np.zeros(18)
            x[ids]=rng.uniform(.55,4.1,k)*rng.choice([-1,1],k)
            x[3+ids]=np.tan(np.deg2rad(rng.uniform(2.,5.,k)))
            x[6+ids]=rng.uniform(-.48,.48,k)
            x[9:12]=rng.uniform(1.45,1.54,3)
            x[12:14]=rng.uniform(70,140),rng.uniform(7,12)
            x[14:16]=np.tan(np.deg2rad(rng.uniform(-.8,.8,2)))
            x[16:18]=rng.uniform(-1.,1.,2)
            im,pitch,b,params=_camera(x,rng)
            im.save(path)
            p,e,m=inverse.input_data(path,None,str(pitch))
            yield p,e,m,x,b,k
from research.full18.direct_inverse_2026_12_22 import sensor

def assess(p,m,x,b,fn):
    y=fn(p,m)
    ans=landmarks.ends(y)
    pitch=float(inverse.number(m["mm_per_pixel"]))
    t=np.array([0.,1.])
    if ans is None:return (np.inf,np.inf)
    out,_,J,*_=landmarks.snell._rays(x,t,True)
    tar=landmarks.zz(out+b)
    vel=landmarks.zz(J[:,:,6:9]@x[:3])
    v=np.array(ans[:2]);u=np.array(ans[2:4])
    if abs(v-tar).max()>abs(v[::-1]-tar).max():v,u=v[::-1],-u[::-1]
    return abs(v-tar).max()/pitch,np.max(abs(np.angle(vel/u)))*180/np.pi


def tips():
    methods=(picture._ridges,sensor.guide)
    errs=[]
    for p,e,m,x,b,k in fresh([2,3]*16):
        errs.append([assess(p,m,x,b,fn) for fn in methods])
    for fn,row in zip(methods,np.array(errs).transpose(1,0,2)):
        hit=np.sum((row[:,0]<=3)&(row[:,1]<=10))
        print(fn.__name__,"tip medians px and degrees",np.median(row,axis=0),
              "within 3 px and 10 degrees",hit,"/",len(row),flush=True)


def corrections():
    records=[]
    for p,e,m,x,b,k in fresh([1,2,3]*4,seed=24681):
        y=np.unique(np.array(p,float),axis=0)
        pitch=float(e)/3
        rng=np.random.default_rng(len(y))
        a=x.copy()
        a[:3]+=rng.normal(0,.003,3)*(a[:3]!=0)
        a[6:9]+=rng.normal(0,.003,3)*(a[:3]!=0)
        initial=b+pitch*rng.normal(0,1.2,2)
        before=free.evaluate(a,complex(*initial),y,free.cKDTree(y))
        after=sensor.refine(p,m,{k:before})[k]
        def proved(v):
            result=free.certify(p,e,{k:v})
            return result["witness"] is not None and inverse.verify(p,e,result)
        records.append([before["score"]/pitch,after["score"]/pitch,proved(before),proved(after)])
    out=np.array(records)
    print("before/after median sampled px",np.median(out[:,:2],axis=0),
          "before/after verified",out[:,2:].sum(axis=0).astype(int),"/",len(out))


if __name__=="__main__":
    tips()
    corrections()
