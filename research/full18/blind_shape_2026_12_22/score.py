"""Recheck all predictions, export results, and compare with the independent forward model."""
from . import benchmark as b, stress
from .benchmark import np, json, argparse, HERE
from .recover import FIELDS,number
from scipy.spatial import cKDTree
import csv
from math import ceil


def _row(group,record):
    tag,kind=record["id"],record["input"]
    path=HERE/group/(tag+("_"+kind if group=="predictions" else "")+".json")
    proof=json.loads(path.read_text(encoding="utf-8"))
    unit="px" if kind=="image" else "mm"
    scale=number(proof["image"]["mm_per_pixel"]) if unit=="px" else 1
    w=proof["witness"]
    upper=ceil(100000*number(w["path"]["upper_mm"])/scale)/100000 if w else ""
    if w:
        x=np.array([float(number(w["hardware"][key])) for key in FIELDS])
        times=np.arange(8192)*w["period_s"]/8192
        independent=b.trials._forward(x,times)
        from .propose import snell
        maxdiff=abs(independent-snell.forward(x,times)).max()
        if maxdiff>1.e-10:
            raise ArithmeticError("independent forward models disagree")
        if kind=="image":
            meta=proof["image"]
            pts,_=b.recover.image_points(path.with_name(tag+".png"),
                                        mm_per_pixel=meta["mm_per_pixel"])
            near=cKDTree(np.asarray(pts,float)).query(independent)[0].max()
            if near>float(number(w["path"]["curve_to_points_mm"]))+1.e-10:
                raise ArithmeticError("independent trajectory lies outside certificate")
    test=proof["exclusion"]
    return dict(pattern=tag,source=kind,generated=record["generated"],
                status=record["status"],lower=record["minimum_at_least"],
                upper=record["working_count"],turns=" ".join(map(str,record["turns"] or [])),
                rate_set_match=record["rate_set_matches"],distance_upper=upper,unit=unit,
                exclusion=(test["receipt"].get("kind",test["test"]) if test else ""))


def replay():
    table=[]
    for group in ("predictions","stress_results"):
        root=HERE/group
        for key in ("initial_sources","final_sources"):
            if json.loads((root/(key+".json")).read_text())!=b._hashes():
                raise ValueError("source fingerprint changed for "+group)
        if group=="predictions":
            rows=b.check(root)
        else:
            rows=[dict(r,input="image") for r in stress.run(root,False)]
        table.extend(_row(group,r) for r in rows)
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=b.Path,help="new CSV to create")
    args=p.parse_args()
    rows=replay()
    if args.output:
        with args.output.open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for source in ("image","cloud"):
        for controls in (False,True):
            r=[i for i in rows if i["source"]==source and i["pattern"].startswith("p1")==controls]
            print(source,"controls" if controls else "regular",len(r),
                  "minimum",sum(i["status"]=="MINIMUM" for i in r),
                  "generator count",sum(i["generated"]==i["upper"] for i in r),
                  "rate set",sum(i["rate_set_match"] for i in r),
                  "maximum bound",max(i["distance_upper"] for i in r),r[0]["unit"])


if __name__=="__main__":
    main()
