"""Separate two-wedge pass to distinguish tolerance from search range."""
from . import profile as p
from . import rotation as rot
from .profile import Q,HERE,np,json
from .rotation import panels
from research.full18.blind_shape_2026_12_22 import recover
import argparse

FOLDER=HERE/"direct"


def direct(pts,e,cap):
    # Existence and minimality have a short positive certificate. Trying
    # construction first avoids an expensive all-angle sweep on a dense mask.
    pts,e=recover._problem(pts,e)
    no=recover.lower.exclude(pts,e,1)
    if no is None:
        return None
    w=recover._proof(pts,e,2,cap,14,4)
    if w is None:
        return None
    d=dict(format=recover.FORMAT,model=recover.MODEL,epsilon_mm=str(e),
           status="MINIMUM",lower_count=2,upper_count=2,
           exclusion=dict(test="symmetry",receipt=no),witness=w)
    if not recover.verify(pts,e,d):
        raise ValueError("bad proof")
    return d


def check(create):
    if create:
        FOLDER.mkdir()
    outputs=[]
    for tag,pts,pitch in rot.targets():
        if tag.startswith("T"):
            wide=dict((test,e) for test,e,cap in p.conditions(pts,None))["five_percent"]
        else:
            wide=Q(3,10)
        for mode,e,cap in (("3px_10",pitch*3,10),("5pc_5",wide,5),("5pc_10",wide,10)):
            path=FOLDER/(tag+"_"+mode+".json")
            if create:
                d=direct(pts,e,cap)
                with path.open("x") as f:
                    json.dump(d,f,indent=1)
            else:
                d=json.loads(path.read_text())
            if d and not recover.verify(pts,e,d):
                raise ArithmeticError("bad result")
            row=dict(panel=tag,test=mode,turns=None,upper_px=None)
            if d:
                w=d["witness"]["path"]
                row.update(turns=w["turns"],upper_px=float(Q(w["upper_mm"])/pitch))
            outputs.append(row)
            print(tag,mode,row["turns"],row["upper_px"],flush=True)
    return outputs


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--create",action="store_true")
    check(a.parse_args().create)
