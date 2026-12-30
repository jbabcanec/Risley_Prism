"""Independent synthetic camera battery. Run from Wedge root with python -B -m."""
import os
for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

from pathlib import Path
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import csv
import json
import time

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from research.full18.blind_shape_2026_12_22 import trials, recover, verify_curve, benchmark
from research.full18.blind_shape_2026_12_22.recover import FIELDS

ROOT=Path(__file__).resolve().parent
K=((1,),(-1,),(-2,5),(3,4),(-3,2,5),(5,-4,1))
CONDITIONS=("plain","camera","calibrated","decentered","defect")
SIDE=513
SHIFT=(6,-8)
SEED=58804305
PERIOD=80
PITCH=Q(7,100)
PIXELS=3


def optics():
    rng=np.random.default_rng(SEED)
    for j in rng.permutation(len(K)):
        k=K[j]
        n=len(k)
        wedge=np.tan(np.deg2rad(3+53/60+rng.uniform(-29,29,n)/3600))
        x=[i/PERIOD for i in k]+[0.]*(3-n)+wedge.tolist()+[0.]*(3-n)
        x+=rng.uniform(-.5,.5,n).tolist()+[0.]*(3-n)+[1.51509]*3
        x+=[float(rng.uniform(105,125)),float(rng.uniform(6,10)),0.,0.,0.,0.]
        yield x


def draw(x,index):
    # Equal line weight before camera field and PSF, exposure is not a dwell map.
    rng=np.random.default_rng(SEED+123+index)
    y=trials._forward(x,np.linspace(0,PERIOD,16385))
    px=y*np.array([1.,-1.])/float(PITCH)+256
    if px.min()<16 or px.max()>SIDE-17:
        raise ArithmeticError("would clip a scan")
    hi=Image.new("L",(SIDE*3,SIDE*3),0)
    ImageDraw.Draw(hi).line(list(map(tuple,np.rint(3*px+1).astype(int).tolist())),fill=255,width=8)
    bare=np.asarray(hi,float).reshape(SIDE,3,SIDE,3).mean(axis=(1,3))/255
    def u8(values):
        return np.rint(np.clip(values,0,255)).astype(np.uint8)
    plain=u8(11+230*bare)
    yy,xx=(np.indices(bare.shape)-256)/256
    field=.88+.09*np.cos(4*xx-2*yy)-.065*yy-.045*(xx**2+yy**2)
    light=11+3*xx+230*gaussian_filter(bare*field,.85)
    camera=u8(rng.poisson(4*light)/4+rng.normal(0,2.5,bare.shape))
    shift=np.roll(camera,SHIFT[::-1],axis=(0,1))
    hot=camera.copy()
    hot[19,17]=255
    return dict(plain=plain,camera=camera,calibrated=shift,decentered=shift,defect=hot)


def sha(p):
    return sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def inputs(folder,i,mode):
    name="shift" if mode in ("calibrated","decentered") else mode
    return folder/f"{i:02d}_{name}.png"


def points(path,mode):
    origin=(256+SHIFT[0],256+SHIFT[1]) if mode=="calibrated" else None
    pts,m=recover.image_points(path,origin=origin)
    return pts,PIXELS*Q(m["mm_per_pixel"]),m


def freeze():
    return dict(solver=benchmark._hashes(),protocol=sha(Path(__file__)))


def predict(folder):
    folder.mkdir()
    before=freeze()
    (folder/"freeze.json").write_text(json.dumps(before,indent=2)+"\n")
    for i,x in enumerate(optics()):
        for mode,im in draw(x,i).items():
            if mode!="decentered":
                Image.fromarray(im).save(inputs(folder,i,mode))
    for mode in CONDITIONS:
        for i in range(len(K)):
            path=inputs(folder,i,mode)
            pts,eps,meta=points(path,mode)
            start=time.perf_counter()
            d=recover.solve(pts,eps)
            d["image"]=meta
            with (folder/f"{i:02d}_{mode}.json").open("x") as out:
                json.dump(d,out,indent=1)
                out.write("\n")
            print(i,mode,d["status"],d["upper_count"],round(time.perf_counter()-start,2),flush=True)
    if freeze()!=before:
        raise ArithmeticError("frozen source changed")


def check(folder):
    if json.loads((folder/"freeze.json").read_text())!=freeze():
        raise ArithmeticError("source changed")
    rows=[]
    for i,x in enumerate(optics()):
        images=draw(x,i)
        for mode in CONDITIONS:
            path=inputs(folder,i,mode)
            with Image.open(path) as pic:
                if not np.array_equal(np.asarray(pic),images[mode]):
                    raise ValueError("input changed")
            pts,eps,m=points(path,mode)
            d=json.loads((folder/f"{i:02d}_{mode}.json").read_text())
            claimed=bool(d["witness"] or d["exclusion"])
            if d["image"]!=m or (claimed and not recover.verify(pts,eps,d)):
                raise ValueError("invalid receipt")
            # Check image capture itself at true calibration and true origin.
            actual_origin=(262,248) if mode in ("calibrated","decentered") else (256,256)
            true_pts,_=recover.image_points(path,origin=actual_origin,mm_per_pixel=PITCH)
            gen=verify_curve.certify(true_pts,PIXELS*PITCH,x,PERIOD)
            if mode=="defect":
                # Exact obstruction independent of any optical model.
                z=((17-256)*PITCH,(256-19)*PITCH)
                if z not in true_pts or not all((a-z[0])**2+(b-z[1])**2>(2*PIXELS*PITCH)**2
                        for a,b in true_pts if (a,b)!=z):
                    raise ValueError("outlier not isolated")
            w=d["witness"]
            predicted=[]
            bound=""
            if w:
                scale=Q(m["mm_per_pixel"])
                xr=[float(Q(w["hardware"][key])) for key in FIELDS]
                times=np.arange(8192)*w["period_s"]/8192
                dist=cKDTree(np.asarray(pts,float)).query(trials._forward(xr,times))[0].max()
                if dist>float(Q(w["path"]["curve_to_points_mm"]))+1.e-10:
                    raise ArithmeticError("independent forward check failed")
                predicted=w["path"]["turns"]
                bound=np.ceil(10000*float(Q(w["path"]["upper_mm"])/scale))/10000
            actual=[round(k*PERIOD) for k in x[:3] if k]
            rows.append(dict(id=i,mode=mode,pixels=len(pts),generated=len(actual),
                  generating_fit_at_true_registration=bool(gen),status=d["status"],
                  lower=d["lower_count"],upper=d["upper_count"],bound_px=bound,
                  turn_set_matches=benchmark.key(actual)==benchmark.key(predicted),
                  generated_turns=" ".join(map(str,actual)),design_turns=" ".join(map(str,predicted))))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict",type=Path)
    parser.add_argument("--check",type=Path,default=ROOT/"frozen")
    parser.add_argument("--csv",type=Path)
    args=parser.parse_args()
    if args.predict:
        predict(args.predict)
    else:
        rows=check(args.check)
        if args.csv:
            with args.csv.open("x",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for mode in CONDITIONS:
            cases=[r for r in rows if r["mode"]==mode]
            print(mode,len(cases),"generated valid",sum(r["generating_fit_at_true_registration"] for r in cases),
                  "design",sum(r["upper"] is not None for r in cases),
                  "minimum match",sum(r["status"]=="MINIMUM" and r["upper"]==r["generated"] for r in cases),
                  "turn sets",sum(r["turn_set_matches"] for r in cases))
