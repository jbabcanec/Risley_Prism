"""Second complete run with support registration. Retain the initial run.

Each representation is fitted on its own at every count. Select the lower
sampled symmetric error from the two general solvers before certification.
The crossed evaluation applies each two-active result to the other rendering
without changing any parameter or moving the origin.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import json,argparse
from time import perf_counter
from hashlib import sha256
from fractions import Fraction as Q
from . import experiment as ex,registration,field
HERE=ex.HERE
SCORES=HERE/"comparison.json"


def hashes():
    h=ex.hashes()
    for name in ("registration.py","landmarks.py","free.py","comparison.py","measured.json"):
        h[name]=sha256((HERE/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return h


def execute(create=False):
    digest=hashes()
    first=json.loads(ex.SCORES.read_text(encoding="utf-8"))
    if first["hashes"]!=ex.hashes():
        raise ValueError("baseline source changed")
    targets={tag:(p,pitch) for tag,p,pitch in field.targets()}
    if create:
        if SCORES.exists():
            raise FileExistsError(SCORES)
        rows={}
        for tag,(p,pitch) in targets.items():
            start=perf_counter()
            alt=registration.recover(p,Q(first["records"][tag]["eps"]))
            rows[tag]=dict(solutions={str(k):v for k,v in alt.items()},seconds=perf_counter()-start)
            print(tag,"registered",[(k,z["x"][:3],round(z["score"],5))
                  for k,z in alt.items()],flush=True)
    else:
        data=json.loads(SCORES.read_text(encoding="utf-8"))
        if data["hashes"]!=digest:
            raise ValueError("protocol changed")
        rows=data["records"]
    for tag,(p,pitch) in targets.items():
        row=rows[tag]
        for k,a in row["solutions"].items():
            x=a["x"]
            if sum(x[i+3]>0 and x[i+9]>1 for i in range(3))!=int(k):
                raise ValueError("count mismatch")
            if create:
                a["proof"]=field.measure(p,x,a["shift"],tol=".0004")
            elif not field.verify(p,x,a["shift"],a["proof"]):
                raise ValueError("invalid proof")
        old=first["records"][tag]["solutions"]
        best={k:min([old[k],row["solutions"][k]],key=lambda q:q["score"]) for k in ("1","2","3")}
        which={k:("original" if a is old[k] else "registered") for k,a in best.items()}
        pair=best["2"]
        other=tag[:3]+("cloud" if tag.endswith("image") else "image")
        if create:
            row["selected"]=which
            row["pair_crossed"]=field.measure(targets[other][0],pair["x"],pair["shift"],tol=".0004")
        elif which!=row["selected"] or not field.verify(targets[other][0],pair["x"],pair["shift"],row["pair_crossed"]):
            raise ValueError("cross match differs")
        print(tag,which,[(k,round(a["proof"]["hausdorff_mm"][1],6)) for k,a in best.items()],
              pair["x"][:3],round(pair["proof"]["rms_points_mm"][1],6),flush=True)
    if hashes()!=digest:
        raise ValueError("implementation changed")
    if create:
        with SCORES.open("x",encoding="utf-8") as f:
            json.dump(dict(hashes=digest,records=rows),f,indent=1,allow_nan=False)


def selected():
    first=json.loads(ex.SCORES.read_text(encoding="utf-8"))["records"]
    rerun=json.loads(SCORES.read_text(encoding="utf-8"))["records"]
    return {tag:({k:(first if v=="original" else rerun)[tag]["solutions"][k]
                  for k,v in r["selected"].items()},r["pair_crossed"],first[tag]) for tag,r in rerun.items()}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    execute(ap.parse_args().create)
