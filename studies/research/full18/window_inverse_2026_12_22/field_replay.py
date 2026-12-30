"""Fixed public picture solver on all prior main publication and stock masks.

Reuse exactly the earlier pitch and the native three-pixel allowance. Do
not pass source counts, ratios, crop changes, original clock or paths to
the solver. Shift masks by a common translation to an empty border.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import argparse, json
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from PIL import Image
from . import inverse,picture,camera_battery
from research.full18.realistic_shape_2026_12_22 import rotation
from research.full18.blind_shape_2026_12_22.recover import image_points

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/"realistic_shape_2026_12_22"


def subjects():
    for i in range(16):
        path=ARCHIVE/"stock"/"runs"/f"p{i:02d}.png"
        p,m=image_points(path)
        yield path.stem,"stock_"+("closed" if i%4<2 else "finite")+"_"+("offset" if i%2 else "centered"),p,Q(m["mm_per_pixel"])
    for tag,p,pitch in rotation.targets():
        if len(tag)==2:
            yield tag,"publication",p,pitch


def raster(p,pitch,path):
    left=min(x for x,y in p)
    top=max(y for x,y in p)
    pixels=[((x-left)/pitch,(top-y)/pitch) for x,y in p]
    if any(u.denominator!=1 or v.denominator!=1 for u,v in pixels):
        raise ValueError("off grid")
    w,h=[int(max(a))+9 for a in zip(*pixels)]
    im=Image.new("L",(w,h),0)
    for u,v in pixels:
        im.putpixel((4+int(u),4+int(v)),255)
    im.save(path)
    a,e,m=inverse.input_data(path,None,str(pitch))
    dx,dy=map(Q,m["origin_px"])
    shift=(left+(dx-4)*pitch,top+(4-dy)*pitch)
    if {(x+shift[0],y+shift[1]) for x,y in a}!=set(p) or e!=3*pitch:
        raise ArithmeticError("changed mask")
    return a,e,m,shift


def hashes():
    names=(*camera_battery.hashes(),"field_replay.py")
    return {f:sha256((HERE/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in names}


def run(create=False):
    result=HERE/"field_scores.json"
    digest=hashes()
    if create:
        if result.exists():
            raise FileExistsError(result)
        saved={}
    else:
        saved=json.loads(result.read_text(encoding="utf-8"))
        if saved["hashes"]!=digest:
            raise ValueError("changed implementation")
    rows=[]
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"mask.png"
        for tag,group,p,pitch in subjects():
            a,e,m,shift=raster(p,pitch,path)
            if create:
                start=perf_counter()
                out=picture.recover(path,mm_per_pixel=str(pitch))
                seconds=perf_counter()-start
            else:
                rec=saved["rows"][len(rows)]
                out=rec["prediction"]
                seconds=rec["seconds"]
            d=out["result"]
            if out["image"]!=m or d["input_sha256"]!=inverse._setup(a,e)[2]["input_sha256"]:
                raise ValueError("different target")
            if d["witness"] or d["exclusion"]:
                if not inverse.verify(a,e,d):
                    raise ValueError("evidence failed")
            elif d["status"]!="UNKNOWN":
                raise ValueError("unsupported decision")
            row=dict(subject=tag,group=group,offset_mm=list(map(str,shift)),
                     seconds=seconds,prediction=out)
            if not create and rec!=row:
                raise ValueError("changed subject")
            rows.append(row)
            print(tag,group,d["status"],d["lower_count"],d["upper_count"],round(seconds,2),flush=True)
    if len(rows)!=28 or hashes()!=digest:
        raise ValueError("protocol changed")
    if create:
        with result.open("x",encoding="utf-8") as f:
            json.dump(dict(hashes=digest,rows=rows),f,indent=1)
    elif len(saved["rows"])!=len(rows):
        raise ValueError("extra entries")
    print(Counter((r["group"],r["prediction"]["result"]["status"]) for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    run(parser.parse_args().create)
