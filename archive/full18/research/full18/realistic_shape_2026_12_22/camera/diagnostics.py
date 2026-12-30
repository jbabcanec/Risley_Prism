"""Post-hoc diagnostics for camera/run.py. Frozen scores are unchanged."""
from .run import ROOT,recover,inputs,points,json,K,PIXELS,np,Q
from scipy.ndimage import convolve
from PIL import Image


def free_origin_circle(path):
    # Algebraic circle fit proposes an alternate optical origin on all
    # six displaced drawings. No generating center or count is supplied.
    pts,_=recover.image_points(path,mm_per_pixel=1)
    xy=np.array(pts,float)
    mat=np.column_stack((2*xy,np.ones(len(pts))))
    u,v,_=np.linalg.lstsq(mat,np.sum(xy**2,axis=1),rcond=None)[0]
    origin=[float(round(256+u,3)),float(round(256-v,3))]
    shifted,m=recover.image_points(path,origin=origin)
    e=PIXELS*Q(m["mm_per_pixel"])
    if recover.lower.exclude(shifted,e,1):
        return None
    d=recover.solve(shifted,e)
    if d["upper_count"]==1 and recover.verify(shifted,e,d):
        return origin,d
    return None


def singleton_test(folder,i):
    path=inputs(folder,i,"defect")
    _,_,meta=points(path,"defect")
    with Image.open(path) as pic:
        arr=np.array(pic,int)
    bg=np.median(np.r_[arr[0],arr[-1],arr[:,0],arr[:,-1]])
    z=(abs(arr-bg)>=meta["contrast"])
    neighbours=convolve(z.astype(int),np.ones((3,3),int),mode="constant",cval=0)
    single=z & (neighbours==1)
    assert single.sum()==1
    arr[single]=bg
    contrast=abs(arr-bg)
    y,x=np.nonzero(contrast>=max(1,round(.5*contrast.max())))
    original,_=recover.image_points(inputs(folder,i,"camera"),mm_per_pixel=1)
    assert original==[(int(a)-256,256-int(b)) for b,a in zip(y,x)]
    clean,eps,_=points(inputs(folder,i,"camera"),"camera")
    d=json.loads((folder/f"{i:02d}_camera.json").read_text())
    assert d["witness"] and recover.verify(clean,eps,d)


def main():
    folder=ROOT/"frozen"
    for i in range(len(K)):
        singleton_test(folder,i)
        result=free_origin_circle(inputs(folder,i,"calibrated"))
        print(i,"single removed, exact foreground restored. Alternate one-wedge center",
              result[0] if result else "not found")


if __name__=="__main__":
    main()
