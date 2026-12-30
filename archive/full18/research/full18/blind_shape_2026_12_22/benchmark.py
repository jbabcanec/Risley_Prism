"""Run a fixed search before revealing synthetic labels. Use --check for replay."""
import os
for _name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_name] = "1"
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from PIL import Image,ImageDraw
from . import trials,recover
from .recover import number

HERE = Path(__file__).resolve().parent
SCALE = "0.03"
SIDE = 769


def _picture(truth):
    # A drawing of the generating curve. No timing, rate, ordering, color,
    # anti-alias weights, file labels or hardware metadata reach the search.
    x = np.array(truth["hardware"],float)
    t = np.linspace(0,truth["period"],16385)
    y = trials._forward(x,t)
    v = np.rint(y*np.array([1.,-1.])/float(SCALE)+(SIDE-1)/2).astype(int)
    if v.min()<3 or v.max()>=SIDE-3:
        raise ValueError("clipped synthetic image")
    im = Image.new("L",(SIDE,SIDE),255)
    ImageDraw.Draw(im).line([tuple(row) for row in v.tolist()],fill=0,width=2)
    return im


def _patterns(folder,create):
    for records in [trials.cases(),trials.controls()]:
        for tag,points,e,truth in records:
            path = folder/(tag+".png")
            if create:
                _picture(truth).save(path)
            else:
                with Image.open(path) as im:
                    if im.size!=(SIDE,SIDE) or im.tobytes()!=_picture(truth).tobytes():
                        raise ValueError("image differs from generator")
            yield tag,"cloud",points,e,None
            image,meta = recover.image_points(path,mm_per_pixel=SCALE)
            yield tag,"image",image,e,meta


def _hashes():
    return {s:sha256((HERE/s).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for s in ("propose.py","recover.py","trials.py","lower.py","radial.py","verify_curve.py")}


def predict(folder):
    folder.mkdir()
    start = _hashes()
    (folder/"initial_sources.json").write_text(json.dumps(start,indent=2)+"\n",encoding="utf-8")
    for tag,kind,pts,e,meta in _patterns(folder,True):
        t = perf_counter()
        d = recover.solve(pts,e)
        elapsed = perf_counter()-t
        if meta is not None:
            d["image"] = meta
        if (d["witness"] or d["exclusion"]) and not recover.verify(pts,e,d):
            raise ValueError("verification failed")
        with (folder/f"{tag}_{kind}.json").open("x",encoding="utf-8") as out:
            json.dump(d,out,indent=1,allow_nan=False)
            out.write("\n")
        print(tag,kind,"prediction saved",round(elapsed,3),flush=True)
    if start!=_hashes():
        print("Some source files changed during this run. Check differences.")
    (folder/"final_sources.json").write_text(json.dumps(_hashes(),indent=2)+"\n",encoding="utf-8")


def key(k):
    z = sorted(t for t in k if t)
    return min(z,sorted(-t for t in z))


def check(folder):
    truth = {k:h for rows in (trials.cases(),trials.controls()) for k,_,_,h in rows}
    scores = []
    for tag,kind,pts,e,meta in _patterns(folder,False):
        d = json.loads((folder/f"{tag}_{kind}.json").read_text(encoding="utf-8"))
        if d.get("image")!=meta or ((d["witness"] or d["exclusion"]) and
                                   not recover.verify(pts,e,d)):
            raise ValueError("bad prediction for "+tag)
        z = recover.summary(d)
        h = truth[tag]
        scores.append(dict(id=tag,input=kind,generated=h["count"],**z,
                           rate_set_matches=key(z["turns"] or [])==key(h["turns"])))
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predict",type=Path,help="new directory for predictions only")
    ap.add_argument("--check",type=Path,default=HERE/"predictions",help="replay and score a completed run")
    a = ap.parse_args()
    if a.predict:
        predict(a.predict)
        return
    for s in check(a.check):
        print(s["id"],s["input"],s["generated"],s["status"],s["minimum_at_least"],
              s["working_count"],s["turns"],s["rate_set_matches"])
    return 0


if __name__=="__main__":
    main()
