"""Apply the same exact-tolerance exclusion rules to all frozen predictions."""
import json
import argparse
import csv
from io import StringIO
from collections import Counter
from . import propose_battery as battery
from . import inverse


def rows():
    frozen=json.loads(battery.SCORES.read_text())
    if frozen["hashes"]!=battery.hashes() or frozen["seed"]!=battery.SEED:
        raise ArithmeticError("protocol changed")
    e=battery.EPS
    scores=[]
    for (meta,points,x,b),record in zip(battery.generate(),frozen["records"],strict=True):
        if any(record[k]!=v for k,v in meta.items()):
            raise ArithmeticError("image changed")
        p,e,h=inverse._setup(points,e)
        lo,no=inverse._obstructions(p,e)
        design=record["result"]
        w=None if design["status"]=="UNKNOWN" else dict(design,kind="continuous_v1")
        receipt=inverse._result(h,lo,no,w)
        if (w or no) and not inverse.verify(p,e,receipt):
            raise ArithmeticError("replay failed")
        scores.append(dict(subject=meta["subject"],group=meta["group"],
                    generated=meta["original_count"],status=receipt["status"],
                    lower=receipt["lower_count"],upper=receipt["upper_count"],
                    exclusion=no["kind"] if no else None,epsilon_mm=str(e)))
    out=StringIO()
    writer=csv.DictWriter(out,fieldnames=list(scores[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(scores)
    print(Counter((z["group"],z["status"],z["generated"],z["lower"],z["upper"]) for z in scores))
    return out.getvalue()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    opts=ap.parse_args()
    dest=battery.HERE/"counts.csv"
    body=rows()
    if opts.create:
        with dest.open("x",encoding="utf-8",newline="") as f:
            f.write(body)
    if body!=dest.read_text(encoding="utf-8"):
        raise ValueError("score mismatch")
