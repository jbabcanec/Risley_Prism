"""Compare two valid scanner settings on exactly the same calibrated PNG."""
from .solver import inverse,verify
from .resolution import OUT,PITCH
from research.full18.realizability_2026_12_22.engine.proof import FIELDS
from pathlib import Path
from fractions import Fraction as Q
from math import degrees,atan
from io import StringIO
import json,csv,argparse

ROOT=Path(__file__).resolve().parent


def run(create=False):
    p,e,m=inverse.input_data(ROOT/"Example.png",None,PITCH)
    row=json.loads(OUT.read_text(encoding="utf8"))["rows"][0]
    blind=json.loads((ROOT/"Example.json").read_text(encoding="utf8"))
    if row["out"]!=blind or not verify(p,e,m,blind):
        raise ArithmeticError("bad image or design")
    ref=row["generator"]
    other=dict(ref,kind="continuous_v1")
    if not inverse._check_upper(p,e,other) or ref["count"]!=3:
        raise ArithmeticError("source does not reproduce the input")
    fit=blind["result"]["witness"]
    def vector(a):
        x=list(map(Q,a["settings"]))
        T=Q(a["duration_s"])
        keys=["advance_"+str(i+1)+"_turns" for i in range(3)]+list(FIELDS[3:])
        b=dict(zip(keys,[t*T for t in x[:3]]+x[3:],strict=True))
        b.update(zip(("shift_x_mm","shift_y_mm"),map(Q,a["translation_mm"]),strict=True))
        return b
    a,b=vector(ref),vector(fit)
    s=StringIO()
    w=csv.writer(s,lineterminator="\n")
    w.writerow(("quantity","generating_design","recovered_design","absolute_difference",
                "lower_bound_on_worst_case_estimation_error_in_this_chart"))
    for k,x in a.items():
        y=b[k]
        w.writerow((k,float(x),float(y),float(abs(x-y)),str(abs(x-y)/2)))
    for i in range(1,4):
        x,y=(degrees(atan(float(z["r"+str(i)]))) for z in (a,b))
        w.writerow(("wedge_angle_"+str(i)+"_deg",x,y,abs(x-y),""))
    # Numerical comparison, not an estimator bound for angles on a circle.
    w.writerow(("verified_upper_pixels",float(Q(ref["upper_mm"])/PITCH),float(Q(fit["upper_mm"])/PITCH),"",""))
    path=ROOT/"Example.csv"
    if create:
        with path.open("x",encoding="utf8",newline="") as f:
            f.write(s.getvalue())
    if path.read_text(encoding="utf8")!=s.getvalue():
        raise ArithmeticError("table differs")
    print("half difference in slot 3 index",float(abs(a["n3"]-b["n3"])/2),
          "in gap (mm)",float(abs(a["gap_mm"]-b["gap_mm"])/2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    run(parser.parse_args().create)
