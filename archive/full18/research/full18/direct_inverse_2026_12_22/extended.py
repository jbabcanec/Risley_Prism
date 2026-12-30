"""Evaluate the optional partial-cycle fallback over every base protocol.

Reuse only affirmative base witnesses on inputs where the extended pipeline
returns directly from the same base call. All other inputs go through the
unchanged full solver. No generating count is used by the search.
"""
from . import battery as b,challenge as c,solver
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import json,argparse

OUT=b.HERE/"extended.json"


def run(create=False,workers=4):
    digest=b.hashes()
    for path in [Path(__file__),Path(solver.__file__),Path(solver.obstruction.__file__),
                 Path(c.crop.__file__),Path(c.__file__)]+[b.HERE/(g+".json") for g in b.GROUPS]:
        digest[path.name]=sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    if create:
        if OUT.exists():
            raise FileExistsError(OUT)
        extra={}
    else:
        d=json.loads(OUT.read_text(encoding="utf8"))
        if d["hashes"]!=digest:
            raise ValueError("changed source")
        extra=d["extensions"]
    with TemporaryDirectory() as tmp,ProcessPoolExecutor(max_workers=workers) as pool:
        groups={}
        required={}
        jobs={}
        for g in b.GROUPS:
            rows=json.loads((b.HERE/(g+".json")).read_text())["rows"]
            groups[g]=rows
            for i,(item,row) in enumerate(zip(b.inputs(g,tmp),rows,strict=True)):
                meta,(raw,v),x,shift=item
                if meta!=row["meta"]:
                    raise ValueError("different input")
                p,e,m=b.inverse.input_data(raw,None,v) if v else (raw,b.cloud.EPS,None)
                if row["out"]["result"]["witness"] and not solver.obstruction.exclude(p,e):
                    continue
                if v is None:
                    v=str(e)
                    item=(meta,(raw,v),x,shift)
                key=g+"_"+str(i)
                required[key]=(item,row)
                if create:
                    jobs[pool.submit(c.evaluate,(raw,v))]=key
        for f in as_completed(jobs):
            name=jobs[f]
            extra[name]=f.result()
            print(len(extra),len(jobs),"done",flush=True)
        if set(extra)!=set(required):
            raise ArithmeticError("coverage changed")
        for k,(item,row) in required.items():
            if c.check((item,extra[k]))!=row["source"]:
                raise ValueError("source changed")
            row["out"]=extra[k]
        for group,rows in groups.items():
            print(group)
            b.report(rows)
    if create:
        with OUT.open("x",encoding="utf8") as f:
            json.dump(dict(hashes=digest,extensions=extra),f,indent=1,allow_nan=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args()
    run(a.create,a.workers)
