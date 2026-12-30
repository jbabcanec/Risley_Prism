"""Blind three-count shape search, frozen before opening the prediction results.

The previous mask test and the physical center-coordinate question are
different. Retain the best finite candidate per count even when it fails.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import argparse, json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from fractions import Fraction as Q
from . import shape,field
from research.full18.realistic_shape_2026_12_22 import profile
from research.full18.window_inverse_2026_12_22 import hull

HERE=Path(__file__).resolve().parent
SCORES=HERE/"measured.json"


def hashes():
    refs=[Path(s) for s in ("shape.py","experiment.py","field.py",
          "../realizability_2026_12_22/engine/fit.py","../blind_shape_2026_12_22/propose.py")]
    return {p.as_posix():sha256((HERE/p).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in refs}


def solve():
    records={}
    digest=hashes()
    if SCORES.exists():
        raise FileExistsError(SCORES)
    for tag,p,pitch in field.targets():
        e=3*pitch if tag.endswith("_image") else Q(1,10)
        start=perf_counter()
        answers=shape.recover(p,e)
        runtime=perf_counter()-start
        records[tag]=dict(pitch=str(pitch),eps=str(e),seconds=runtime,
                          solutions={str(k):ans for k,ans in answers.items()})
        print(tag,"search s",round(runtime,2),[(k,v["x"][:3],round(v["score"],4))
                                                   for k,v in answers.items()],flush=True)
    # Measurement starts after every proposal, without feeding results back.
    for tag,p,pitch in field.targets():
        r=records[tag]
        r["floor_squared_mm2"]=str(profile.floor2(p))
        r["one_wedge_exclusion"]=hull.exclude(p,Q(r["eps"]))
        for k,a in r["solutions"].items():
            a["proof"]=field.measure(p,a["x"],a["shift"],tol=".0004")
            print(tag,k,*[round(a["proof"][name][1],6) for name in
                     ("points_to_curve_mm","curve_to_points_mm","rms_points_mm")],flush=True)
    if digest!=hashes():
        raise RuntimeError("implementation changed")
    with SCORES.open("x",encoding="utf-8") as f:
        json.dump(dict(hashes=digest,records=records),f,indent=1,allow_nan=False)


def replay():
    data=json.loads(SCORES.read_text(encoding="utf-8"))
    if data["hashes"]!=hashes():
        raise ValueError("search or measurement changes")
    records=data["records"]
    n=0
    for tag,p,pitch in field.targets():
        r=records[tag]
        e=3*pitch if tag.endswith("_image") else Q(1,10)
        if str(pitch)!=r["pitch"] or str(e)!=r["eps"] or Q(r["floor_squared_mm2"])!=profile.floor2(p):
            raise ValueError("changed data")
        if r["one_wedge_exclusion"] and not hull.verify(p,e,r["one_wedge_exclusion"]):
            raise ArithmeticError("invalid exclusion")
        for k,a in r["solutions"].items():
            x=a["x"]
            if sum(x[i+3]>0 and x[i+9]>1 for i in range(3))!=int(k):
                raise ValueError("wrong count")
            if not field.verify(p,x,a["shift"],a["proof"]):
                raise ArithmeticError("invalid metric")
            n+=1
        print(tag,len(r["solutions"]),"checked",flush=True)
    print("replayed",n,"calibrated measurements")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    if parser.parse_args().create:
        solve()
    else:
        replay()
