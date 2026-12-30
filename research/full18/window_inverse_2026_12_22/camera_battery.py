"""Independent paired optics and raster protocol for blind finite windows.

The only arguments passed to the picture solver are a PNG path and
millimetres per pixel. Proofs target every pixel center in the default
threshold mask, with one free translation and a three-pixel allowance.
No generated images are retained. The generator and fixed seed recreate
each one for independent proof replay.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[_key]="1"

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from . import inverse,propose
from research.full18.realizability_2026_12_22.engine.fit import forward

HERE=Path(__file__).resolve().parent
SCORES=HERE/"camera_scores.json"
SEED=419827561
SIZE=24
WIDTH=513
SCALE=5


def _camera(x,rng):
    # Vary magnification so every scan fits completely on a square sensor.
    # Offsets are unknown to the solver. The image coordinate origin is at
    # the sensor center with the second physical axis pointing upward.
    q=forward(x,np.linspace(0.,1.,32769))
    if not np.isfinite(q).all():
        raise ArithmeticError("invalid source scan")
    bbox_mid=(q.min(axis=0)+q.max(axis=0))/2
    half_span=rng.uniform(179.,212.)
    pitch=Q(ceil(1.e8*np.ptp(q,axis=0).max()/(2*half_span)),10**8)
    shift=rng.uniform(-24.,24.,2)*float(pitch)-bbox_mid
    pixel=(q+shift)*[1,-1]/float(pitch)+(WIDTH-1)/2
    if pixel.min()<12 or pixel.max()>WIDTH-13:
        raise ArithmeticError("cropped trace")
    # Round to the closest subpixel center. Remove consecutive duplicate
    # raster positions only. No closing chord is added.
    sub=np.rint(pixel*SCALE+(SCALE-1)/2).astype(int)
    sub=sub[np.r_[True,np.any(np.diff(sub,axis=0)!=0,axis=1)]]
    raw=Image.new("L",(WIDTH*SCALE,)*2,0)
    thin=ImageDraw.Draw(raw)
    stroke=int(rng.integers(9,12))
    thin.line(list(map(tuple,sub.tolist())),fill=255,width=stroke,joint="curve")
    half=(stroke-1)/2
    for u,v in (sub[0],sub[-1]):
        thin.ellipse((u-half,v-half,u+half,v+half),fill=255)
    plane=np.array(raw,dtype=float).reshape(WIDTH,SCALE,WIDTH,SCALE).mean(axis=(1,3))
    sigma=rng.uniform(.60,.88)
    gradient=rng.uniform(0.,2*np.pi)
    t=np.linspace(-1.,1.,WIDTH)
    along=np.cos(gradient)*t[None,:]+np.sin(gradient)*t[:,None]
    gain=rng.uniform(.74,.86)+.085*along
    light=12+2*along+gain*gaussian_filter(plane,sigma)
    noisy=rng.poisson(4*light)/4+rng.normal(0.,2.5,plane.shape)
    image=Image.fromarray(np.clip(np.rint(noisy),0,255).astype(np.uint8))
    return image,pitch,shift,dict(stroke_px=stroke/SCALE,blur_sigma_px=sigma)


def generate():
    rng=np.random.default_rng(SEED)
    for i,k in enumerate(rng.permutation([1,2,3]*(SIZE//3))):
        n=int(k)
        ids=rng.choice(3,n,replace=False)
        x=np.zeros(18)
        # Signed real advances over the observation window. A common duration
        # is chosen later to respect the native bound of 3.5 turns per second.
        x[ids]=rng.uniform(.45,4.25,n)*rng.choice([-1,1],n)
        x[3+ids]=np.tan(np.deg2rad(rng.uniform(2.,5.,n)))
        x[6+ids]=rng.uniform(-.5,.5,n)
        x[9:12]=rng.uniform(1.45,1.54,3)
        x[12:14]=rng.uniform(70.,140.),rng.uniform(7.,12.)
        x[14:16]=np.tan(np.deg2rad(rng.uniform(-.7,.7,2)))
        x[16:18]=rng.uniform(-1.,1.,2)
        image,pitch,b,params=_camera(x,rng)
        meta=dict(subject=i,original_count=n,pitch=str(pitch),
                  image_sha256=sha256(image.tobytes()).hexdigest(),**params)
        yield image,pitch,x,b,meta


def hashes():
    files=("camera_battery.py","picture.py","propose.py","inverse.py","verify.py",
           "solve.py","extent.py","hull.py","convexity.py")
    return {name:sha256((HERE/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for name in files}


def summarize(records):
    def results(rows):
        n=len(rows)
        ds=[q["prediction"]["result"] for q in rows]
        hits=[d for d in ds if d["witness"] is not None]
        correct=sum(r["original_count"]==d["upper_count"] for r,d in zip(rows,ds))
        proved=sum(d["status"]=="MINIMUM" for d in ds)
        generator=sum(r["generator"] is not None for r in rows)
        bounds=[float(Q(d["witness"]["upper_mm"])/Q(r["pitch"]))
                for r,d in zip(rows,ds) if d["witness"] and "upper_mm" in d["witness"]]
        print("inputs",n,"verified",len(hits),"count agreement",correct,
              "minimum proved",proved,"source verified",generator,
              "worst certificate px",max(bounds,default=None),
              "median seconds",median(r["seconds"] for r in rows))
    for k in range(1,4):
        print("source count",k,end=" ")
        results([q for q in records if q["original_count"]==k])
    print("all",end=" ")
    results(records)


def run(create=False,scores=SCORES):
    h=hashes()
    if create:
        from . import picture
        if scores.exists():
            raise FileExistsError(scores)
        records=[]
    else:
        data=json.loads(scores.read_text(encoding="utf-8"))
        if data["seed"]!=SEED or len(data["records"])!=SIZE:
            raise ValueError("wrong protocol")
        records=data["records"]
        if data["hashes"]!=h:
            print("Implementation changed since discovery. Checking stored proofs against regenerated inputs.")
    with TemporaryDirectory() as temp:
        for i,(img,pitch,x,b,meta) in enumerate(generate()):
            path=Path(temp)/"scan.png"
            img.save(path)
            if create:
                start=perf_counter()
                prediction=picture.recover(path,mm_per_pixel=str(pitch))
                elapsed=perf_counter()-start
            else:
                if any(records[i][key]!=v for key,v in meta.items()):
                    raise ValueError("different rendered image")
                prediction=records[i]["prediction"]
            # Score only after discovery. No true motor or source settings
            # enter the solver. Verify on the original thresholded foreground.
            p,e,info=inverse.input_data(path,None,str(pitch))
            if e!=3*pitch or prediction["image"]!=info:
                raise ValueError("changed image definition")
            result=prediction["result"]
            if result["witness"] is not None or result["exclusion"] is not None:
                if not inverse.verify(p,e,result):
                    raise ArithmeticError("evidence replay failed")
            elif result["status"]!="UNKNOWN":
                raise ArithmeticError("unsupported decision")
            generator=propose._proof(p,e,x,b)
            if create:
                records.append(dict(**meta,seconds=elapsed,generator=generator,prediction=prediction))
                print(i,meta["original_count"],result["status"],result["upper_count"],
                      "source",bool(generator),round(elapsed,3),flush=True)
            elif generator!=records[i]["generator"]:
                raise ArithmeticError("source proof mismatch")
    if h!=hashes():
        raise RuntimeError("source changed during execution")
    if create:
        with scores.open("x",encoding="utf-8") as f:
            json.dump(dict(seed=SEED,hashes=h,records=records),f,indent=1)
    summarize(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true",help="run blind discovery once and score")
    parser.add_argument("--scores",type=Path,default=SCORES)
    args=parser.parse_args()
    run(args.create,args.scores)
