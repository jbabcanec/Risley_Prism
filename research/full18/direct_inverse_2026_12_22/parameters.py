"""Post-fit comparison against the simulated hardware, never used as an initializer."""
from pathlib import Path
from fractions import Fraction as Q
from itertools import permutations
from statistics import median
from math import degrees,atan
from io import StringIO
import csv,json,argparse

HERE=Path(__file__).resolve().parent
DEST=HERE/"Parameters.csv"


def info(w):
    x=[float(Q(v)) for v in w["settings"]]
    duration=float(Q(w["duration_s"]))
    js=[i for i in range(3) if x[i+3]>0 and x[i+9]>1]
    return dict(active=js,advance=[x[j]*duration for j in js],
                angle=[degrees(atan(x[j+3])) for j in js],
                index=[x[j+9] for j in js],screen=x[12],gap=x[13])


def compare(a,b):
    # Only motor advances are compared as an unordered set, with global
    # reversal allowed. Optical slot order matters in the Snell model.
    m=len(a["active"])
    if m!=len(b["active"]):
        return {}
    best=min(max(abs(y-s*x) for y,x in zip(a["advance"],v))
             for s in (1,-1) for v in permutations(b["advance"]))
    def difference(key):
        return max(abs(x-y) for x,y in zip(a[key],b[key]))
    return dict(max_advance_error_turns_up_to_permutation_and_reversal=best,
        max_active_angle_error_deg_in_optical_order=difference("angle"),
        max_active_index_error_in_optical_order=difference("index"),
        same_active_slots=(a["active"]==b["active"]),
        screen_error_mm=abs(a["screen"]-b["screen"]),gap_error_mm=abs(a["gap"]-b["gap"]))


def run(create=False):
    extra=json.loads((HERE/"extended.json").read_text())["extensions"]
    table=[]
    for name in ("camera","fresh","fine","quantized"):
        data=json.loads((HERE/(name+".json")).read_text())["rows"]
        for i,z in enumerate(data):
            a=info(z["source"])
            r=extra.get(name+"_"+str(i),z["out"])["result"]
            w=r["witness"]
            row=dict(protocol=name,frame=i+1,source_count=len(a["active"]),returned_count=r["upper_count"],
                     status=r["status"])
            if w:
                row.update(compare(a,info(w)))
            table.append(row)
    s=StringIO()
    fields=list(dict.fromkeys(k for row in table for k in row))
    w=csv.DictWriter(s,fieldnames=fields,lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    if create:
        with DEST.open("x",encoding="utf-8",newline="") as out:
            out.write(s.getvalue())
    if DEST.read_text(encoding="utf-8")!=s.getvalue():
        raise ArithmeticError("audit differs")
    for groups in (("camera","fresh"),("fine",),("quantized",)):
        match=[r for r in table if r["protocol"] in groups and "same_active_slots" in r]
        print(groups,len(match),"same placements",sum(row["same_active_slots"] for row in match))
        print([(k[:13],round(median(row[k] for row in match),6)) for k in fields[5:] if k!="same_active_slots"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create",action="store_true")
    run(p.parse_args().create)
