"""Frozen unordered inversion of two local experimental figure sets."""
from pathlib import Path
import os, json, argparse
for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from fractions import Fraction as Q
from hashlib import sha256
from io import BytesIO
from time import perf_counter
from research.full18.blind_shape_2026_12_22 import recover,benchmark
import fitz
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
PRIOR=ROOT/"research/full18/blind_shape_2026_12_22/predictions/initial_sources.json"


def source(tag):
    if tag[0]=="D":
        pat,page,j="Duma 2021*",24,702+int(tag[1])-1
    else:
        pat,page,j="Schitea 2013*",9,126+int(tag[1])-1
    path=next((ROOT/"resources/References").glob(pat))
    with fitz.open(path) as doc:
        assert j in [it[0] for it in doc[page-1].get_images()]
        image=doc.extract_image(j)["image"]
    rgb=np.asarray(Image.open(BytesIO(image)).convert("RGB"),int)
    # Neutral dark ink, rejecting colored simulation marks and pale grids.
    mask=(rgb.max(axis=2)<125)&(np.ptp(rgb,axis=2)<65)
    # Fixed registration from printed axes or raster center if absent.
    if tag=="S2":
        cx,cy=(rgb.shape[1]-1)//2,(rgb.shape[0]-1)//2
    else:
        dense=rgb.mean(axis=2)<210
        cx,cy=(int(dense.sum(axis=d).argmax()) for d in (0,1))
        if tag=="D4c":
            # Secondary audit only. D4's three black axis rows are
            # 157..159. The first pass incorrectly centered on row 157.
            cy=int(np.argmax(np.convolve(mask.sum(axis=1),[1,1,1],mode="same")))
        mask[max(cy-1,0):cy+2,:]=False
        mask[:,max(cx-1,0):cx+2]=False
    i,jj=np.nonzero(mask)
    r=np.hypot(jj-cx,i-cy).max()
    scale=Q(round(6.e8/r),10**8)
    pts=[(int(u-cx)*scale,int(cy-v)*scale) for u,v in zip(jj,i)]
    meta=dict(raster_hash=sha256(image).hexdigest(),file=path.name,page=page,xref=j,
              origin=[cx,cy],pixels=len(pts),scale=str(scale),radius_px=float(r))
    return pts,meta


def task(spec):
    tag,mode,check=spec
    start=perf_counter()
    pts,meta=source(tag)
    scale=Q(meta["scale"])
    e,cap=(3*scale,5) if mode=="native" else (Q(3,10),10)
    save=HERE/(tag+"_"+mode+".json")
    if check:
        row=json.loads(save.read_text(encoding="utf-8"))
        assert row["source"]==meta and row["cap"]==cap and Q(row["epsilon"])==e
        d=row["result"]
    else:
        d=recover.solve(pts,e,cap=cap)
    if d["witness"] or d["exclusion"]:
        assert recover.verify(pts,e,d)
    if not check:
        row=dict(source=meta,cap=cap,epsilon=str(e),result=d)
        with save.open("x",encoding="utf-8") as f:
            json.dump(row,f,indent=1,allow_nan=False)
            f.write("\n")
    info=recover.summary(d)
    h=info["verified_upper_mm"]
    print(tag,mode,meta["pixels"],info["status"],info["minimum_at_least"],info["turns"],round(h/float(scale),3) if h else "-",round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    import concurrent.futures
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    opts=parser.parse_args()
    assert benchmark._hashes()==json.loads(PRIOR.read_text(encoding="utf-8"))
    work=[(letter+str(i),mode,not opts.run) for i in range(1,5) for letter in "DS" for mode in ("wide","native")]
    with concurrent.futures.ProcessPoolExecutor(opts.workers) as pool:
        list(pool.map(task,work))
