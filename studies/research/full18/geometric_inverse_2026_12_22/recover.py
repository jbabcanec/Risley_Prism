"""Clock-free geometric proposals with rigorous all-point verification.

The result is checked on the full observation in both directions. Even
UNKNOWN retains proposed designs for inspection. The envelope test never
obtains an exclusion from the numerical search or its cap.
"""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
import argparse
from pathlib import Path
import json
from . import free,registration,shape,field
from research.full18.window_inverse_2026_12_22 import inverse


def recover(points,eps,*,mode="both",ridge=None,cycle_cap=12,open_cap=5,measure=False):
    if mode not in ("open","cycle","both"):
        raise ValueError("mode must be open, cycle or both")
    p,e,h=inverse._setup(points,eps)
    direct=inverse.recover(p,e,discover=False)
    candidates={}
    if direct["status"]=="UNKNOWN" and len(p)>=3:
        if mode!="cycle" and len(p)>=10:
            candidates["open"]=free.recover(p,e,cap=open_cap,ridge=ridge)
        if mode!="open":
            candidates["cycle"]=shape.recover(p,e,cap=cycle_cap)
            candidates["registered"]=registration.recover(p,e,cap=cycle_cap)
    records={}
    proofs=[direct]
    for label,bank in candidates.items():
        row={}
        for k,a in bank.items():
            result=free.certify(p,e,{k:a})
            proofs.append(result)
            q=dict(x=a["x"],shift=a["shift"],sampled_error_mm=a["score"],
                   verified_count=result["upper_count"])
            if measure:
                try:
                    q["metric"]=field.measure(p,q["x"],q["shift"])
                except (ArithmeticError,ValueError):
                    q["metric"]=None
            row[str(k)]=q
        records[label]=row
    def score(v):
        w=v["witness"]
        return (v["upper_count"] or 4,float(inverse.number(w.get("upper_mm",0))) if w else float("inf"))
    result=min(proofs,key=score)
    return dict(result=result,candidates=records)


def run(path,eps=None,scale=None,threshold=None,**options):
    p,e,m=inverse.input_data(Path(path),eps,scale,threshold)
    ridge=None
    if m and options.get("mode","both")!="cycle":
        from research.full18.window_inverse_2026_12_22.picture import _ridges
        ridge=_ridges(p,m)
        if len(ridge)<10:
            ridge=None
    return dict(image=m,**recover(p,e,ridge=ridge,**options))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("--eps",help="mm, required on JSON and default three pixels for images")
    ap.add_argument("--mm-per-pixel")
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--mode",choices=("open","cycle","both"),default="both")
    ap.add_argument("--cycle-cap",type=int,default=12)
    ap.add_argument("--open-cap",type=int,default=5)
    ap.add_argument("--measure",action="store_true",help="measure all retained proposals over their continuous curves")
    ap.add_argument("--output",type=Path)
    o=ap.parse_args()
    out=run(o.path,o.eps,o.mm_per_pixel,o.threshold,mode=o.mode,cycle_cap=o.cycle_cap,
            open_cap=o.open_cap,measure=o.measure)
    if o.output:
        with o.output.open("x",encoding="utf-8") as f:
            json.dump(out,f,indent=1,allow_nan=False)
        print({k:out["result"][k] for k in ("status","lower_count","upper_count","epsilon_mm")})
    else:
        print(json.dumps(out,indent=1,allow_nan=False))
