"""Sensitivity only. Draw one recorded pass of centers, retaining startup."""
from .profile import CSV,DEST,HERE,Q,Image,np,csv,json,SOURCES,recover,conditions
from .crosscheck import direct
from PIL import ImageDraw
import argparse

OUT=HERE/"redrawn"


def picture(idx,name):
    with (CSV/("thorlabs_fig10_"+name+".csv")).open(encoding="utf-8-sig") as f:
        pts=[(Q(a["x_mm"]),Q(a["y_mm"])) for a in csv.DictReader(f)]
    n=len(pts)//2
    copies=2 if pts[:n]==pts[n:] else 1
    if copies==2:
        pts=pts[:n]
    meta=json.loads((DEST/f"panel{idx}_calibration.json").read_text())
    pitch=Q(meta["scale"])
    cx,cy=map(Q,meta["origin"])
    xy=[(round(cx+x/pitch),round(cy-y/pitch)) for x,y in pts]
    with Image.open(DEST/f"panel{idx}.png") as src:
        pic=Image.new("L",src.size,255)
    ImageDraw.Draw(pic).line(xy,fill=0,width=1)
    return pic,meta,copies


def run(create):
    if create:
        OUT.mkdir()
    for idx,name in enumerate(SOURCES,1):
        img,meta,copies=picture(idx,name)
        path=OUT/f"T{idx}.png"
        if create:
            img.save(path)
        elif img.tobytes()!=Image.open(path).tobytes():
            raise ValueError("mask mismatch")
        pts,props=recover.image_points(path,mm_per_pixel=meta["scale"],origin=meta["origin"])
        for mode,e,cap in conditions(pts,props):
            if mode not in ("default","five_percent"):
                continue
            dst=OUT/f"T{idx}_{mode}.json"
            if create:
                d=direct(pts,e,10)
                with dst.open("x") as f:
                    json.dump(d,f,indent=1)
            else:
                d=json.loads(dst.read_text())
            if d and not recover.verify(pts,e,d):
                raise ArithmeticError("bad proof")
            print(idx,copies,mode,recover.summary(d) if d else "unresolved",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--create",action="store_true")
    run(a.parse_args().create)
