"""Independent replay and analysis of all retained calibrated two-wedge fits."""
from fractions import Fraction as Q
from math import ceil,isqrt
from pathlib import Path
from io import StringIO
import json,argparse,csv
from . import comparison as study,field
from research.full18.window_inverse_2026_12_22 import hull
from research.full18.realistic_shape_2026_12_22 import profile

HERE=Path(__file__).resolve().parent
CARD=HERE/"Thorlabs.csv"
CERT=HERE/"count_bands.json"


def floor_root_um(sq):
    # Floor in nanometres. Convert the resulting integer to micrometres.
    return isqrt(int(sq*10**12))/1000


def ceil_um(v):
    return ceil(Q(v)*10**6)/1000


def bound(p,r):
    """Check an attained upper and a one-wedge exclusion at a larger error."""
    a=r["2"]
    proof=a["proof"]
    x=a["x"]
    if sum(x[i+3]>0 and x[i+9]>1 for i in range(3))!=2 or not field.verify(p,x,a["shift"],proof):
        raise ArithmeticError("two-wedge proof mismatch")
    e=Q(str(proof["hausdorff_mm"][1]))
    witness=hull.exclude(p,e)
    if not witness:
        raise ArithmeticError("unproved minimum")
    z=Q(witness["strict_error_lower_squared"])
    high=Q(isqrt(int(z*10**12)),10**6)
    low=Q(ceil(e*10**6),10**6)
    if high<low or low<e or high*high>z:
        raise ArithmeticError("empty count interval")
    excluded=hull.exclude(p,high)
    if not excluded or not hull.verify(p,high,excluded):
        raise ArithmeticError("one-wedge proof mismatch")
    return dict(minimum=2,low_mm=str(low),high_mm=str(high),exclusion=excluded,
                metric_sha256=proof["input_sha256"])


def run(create=False):
    data=study.selected()
    rows=[]
    intervals={}
    for tag,p,pitch in field.targets():
        r,c,meta=data[tag]
        floor2=profile.floor2(p)
        if floor2!=Q(meta["floor_squared_mm2"]):
            raise ArithmeticError("connectivity bound changed")
        b=bound(p,r)
        intervals[tag]=b
        proof=r["2"]["proof"]
        d=dict(panel=tag,unique=len(p),pixel_um=float(1000*pitch),
               turns_1=r["2"]["x"][0],turns_2=r["2"]["x"][1],
               rms_low_um=int(Q(proof["rms_points_mm"][0])*10**6)/1000,
               rms_high_um=ceil_um(proof["rms_points_mm"][1]),
               observed_to_path_high_um=ceil_um(proof["points_to_curve_mm"][1]),
               path_to_observed_high_um=ceil_um(proof["curve_to_points_mm"][1]),
               any_continuous_path_floor_um=floor_root_um(floor2),
               fit_upper_um=ceil_um(proof["hausdorff_mm"][1]),
               optimality_gap_upper_um=(ceil(Q(proof["hausdorff_mm"][1])*10**6)-isqrt(int(floor2*10**12)))/1000,
               minimum_two_from_um=float(Q(b["low_mm"])*1000),
               minimum_two_through_um=float(Q(b["high_mm"])*1000),
               best_one_upper_um=ceil_um(r["1"]["proof"]["hausdorff_mm"][1]),
               best_three_upper_um=ceil_um(r["3"]["proof"]["hausdorff_mm"][1]),
               original_tolerance_um=float(Q(meta["eps"])*1000))
        rows.append(d)
        print(tag,d["fit_upper_um"],d["minimum_two_through_um"],d["optimality_gap_upper_um"],flush=True)
    pooled={}
    for key in ("cloud","image"):
        batch=[v["2"]["proof"] for t,(v,_,_) in data.items() if t.endswith(key)]
        n=sum(p["unique_points"] for p in batch)
        squares=[sum(p["unique_points"]*Q(p["rms_points_mm"][i])**2 for p in batch)/n for i in range(2)]
        pooled[key]=dict(n=n,rms_low_um=floor_root_um(squares[0]),
                      rms_high_um=(1+isqrt(int(squares[1]*10**12)))/1000)
    s=StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    info=dict(intervals=intervals,pooled=pooled)
    print(pooled)
    if create:
        if CARD.exists() or CERT.exists():
            raise FileExistsError("old score files")
        with CARD.open("x",encoding="utf-8",newline="") as f:
            f.write(s.getvalue())
        with CERT.open("x",encoding="utf-8") as f:
            json.dump(info,f,indent=1)
    if CARD.read_text(encoding="utf-8")!=s.getvalue() or json.loads(CERT.read_text())!=info:
        raise ArithmeticError("changed scorecard")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
