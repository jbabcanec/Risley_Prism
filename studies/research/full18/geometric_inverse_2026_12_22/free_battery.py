"""Fixed free-window comparison on the earlier 36 unordered simulated subjects."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from hashlib import sha256
from collections import Counter
from pathlib import Path
from time import perf_counter
import argparse,json
from . import free
from research.full18.window_inverse_2026_12_22 import propose_battery as source

HERE=Path(__file__).resolve().parent
SCORES=HERE/"free_scores.json"


def hashes():
    files=[HERE/n for n in ("free_battery.py","landmarks.py","free.py")]
    files.extend(Path(m.__file__) for m in (source,free.snell,free.inverse,free.inverse.window))
    return {p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files}


def run(create=False):
    digest=hashes()
    if create:
        if SCORES.exists():
            raise FileExistsError(SCORES)
        rows=[]
    else:
        data=json.loads(SCORES.read_text(encoding="utf-8"))
        if digest!=data["hashes"]:
            raise ValueError("protocol changed")
        rows=data["rows"]
    metrics=Counter()
    for meta,p,_,_ in source.generate():
        if meta["group"]!="fine":
            continue
        j=meta["subject"]
        if create:
            start=perf_counter()
            a=free.recover(p,source.EPS)
            r=free.certify(p,source.EPS,a)
            rows.append(dict(meta=meta,elapsed=perf_counter()-start,candidates=a,result=r))
        row=rows[j]
        r=row["result"]
        if row["meta"]!=meta:
            raise ValueError("target changed")
        if r["witness"] or r["exclusion"]:
            if not free.inverse.verify(p,source.EPS,r):
                raise ValueError("replay failed")
        elif r["status"]!="UNKNOWN":
            raise ValueError("missing evidence")
        print(j,meta["original_count"],r["status"],r["upper_count"],round(row["elapsed"],2),flush=True)
        metrics[(meta["original_count"],r["status"],r["upper_count"])]+=1
    if len(rows)!=source.SIZE or hashes()!=digest:
        raise ValueError("changing experiment")
    if create:
        with SCORES.open("x",encoding="utf-8") as f:
            json.dump(dict(hashes=digest,rows=rows),f,indent=1,allow_nan=False)
    print(metrics)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
