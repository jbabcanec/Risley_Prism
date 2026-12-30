"""Frozen open-window search on all 24 archived simulated camera frames."""
from . import recover
from research.full18.window_inverse_2026_12_22 import camera_battery as src
from tempfile import TemporaryDirectory
from pathlib import Path
from hashlib import sha256
import argparse,json
from collections import Counter

HERE=Path(__file__).resolve().parent
SCORES=HERE/"raster_scores.json"


def run(create=False):
    files=[HERE/n for n in ("free.py","landmarks.py","recover.py","raster_battery.py")]
    h={p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files}
    h["source"]=src.hashes()
    if create:
        if SCORES.exists():
            raise FileExistsError(SCORES)
        rows=[]
    else:
        data=json.loads(SCORES.read_text(encoding="utf-8"))
        if data["hashes"]!=h or len(data["rows"])!=24:
            raise ValueError("changed protocol")
        rows=data["rows"]
    totals=Counter()
    original=json.loads(src.SCORES.read_text(encoding="utf-8"))
    with TemporaryDirectory() as d:
        path=Path(d)/"frame.png"
        for j,(image,pitch,_,_,meta) in enumerate(src.generate()):
            if not all(original["records"][j][k]==v for k,v in meta.items()):
                raise ValueError("changed simulation")
            image.save(path)
            if create:
                out=recover.run(path,scale=str(pitch),mode="open")
                rows.append(dict(meta=meta,answer=out))
            out=rows[j]["answer"]
            p,e,m=recover.inverse.input_data(path,None,str(pitch))
            r=out["result"]
            if m!=out["image"] or rows[j]["meta"]!=meta:
                raise ValueError("data changed")
            if r["witness"] or r["exclusion"]:
                if not recover.inverse.verify(p,e,r):
                    raise ArithmeticError("replay failed")
            elif r["status"]!="UNKNOWN":
                raise ValueError("missing result")
            totals[(meta["original_count"],r["status"],r["upper_count"])]+=1
            print(j,meta["original_count"],r["status"],r["upper_count"],flush=True)
    if create:
        with SCORES.open("x",encoding="utf-8") as f:
            json.dump(dict(hashes=h,rows=rows),f,indent=1,allow_nan=False)
    print(totals)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
