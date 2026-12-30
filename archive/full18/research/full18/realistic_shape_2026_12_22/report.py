"""Replay the original experimental masks and write or check the scorecard."""
from . import profile as p, rotation, crosscheck
from .profile import HERE, DEST, Q, recover, json, argparse, csv, ceil
from io import StringIO

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def checked(d,pts,e):
    if d is not None and not recover.verify(pts,e,d):
        raise ValueError("invalid evidence")
    return d

def report():
    p.freeze()
    sym=read(HERE/"rotation.json")
    if rotation.rows(sym)!=sym:
        raise ArithmeticError("invalid rotation witness")
    rows=[]
    for tag,pts,pitch in rotation.targets():
        if tag.startswith("T"):
            native=read(DEST/("panel"+tag[1]+"_image_default.json"))
            wide=next(e for mode,e,_ in p.conditions(pts,None) if mode=="five_percent")
        else:
            native=read(HERE/"external"/(tag+"_native.json"))["result"]
            wide=Q(3,10)
        checked(native,pts,3*pitch)
        row=dict(panel=tag,cohort="main" if len(tag)==2 else "follow-up",
                 reported_ratio=rotation.RATIOS[tag],pixels=len(pts),
                 original_3px_cap5=native["status"],
                 reported_family_strict_lower_px=("" if sym[tag]["order"]==1 else
                     sym[tag]["strict_lower_milli_px"]/1000),
                 wide_allowance_px_approx=round(float(wide/pitch),5))
        for mode,e in [("3px_10",3*pitch),("5pc_5",wide),("5pc_10",wide)]:
            d=checked(read(crosscheck.FOLDER/(tag+"_"+mode+".json")),pts,e)
            row["two_wedge_"+mode]=d["status"] if d else "UNKNOWN"
            if d:
                path=d["witness"]["path"]
                slow,fast=sorted([v for v in path["turns"] if v],key=abs)
                if d["lower_count"]!=2 or d["status"]!="MINIMUM" or fast!=slow*row["reported_ratio"]:
                    raise ValueError("unexpected count or speed ratio")
                if mode=="5pc_10":
                    row.update(recovered_ratio=fast//slow,
                               upper_px=ceil(Q(path["upper_mm"])*1000/pitch)/1000)
        rows.append(row)
    rows.sort(key=lambda r:(r["cohort"]!="main",r["panel"]))
    main=[r for r in rows if r["cohort"]=="main"]
    if len(main)!=12:
        raise ValueError("wrong panel count")
    for label in ("original_3px_cap5","two_wedge_3px_10","two_wedge_5pc_5","two_wedge_5pc_10"):
        print(label,sum(r[label]!="UNKNOWN" for r in main),"/",len(main))
    out=StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    args=ap.parse_args()
    content=report()
    path=HERE/"scores.csv"
    if args.create:
        with path.open("x",encoding="utf-8",newline="") as f:
            f.write(content)
    if path.read_text(encoding="utf-8")!=content:
        raise ValueError("scorecard changed")
