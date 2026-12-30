"""Replay complete-cycle minimum counts without using the generator as evidence."""
import json
from fractions import Fraction as Q
from . import shape_battery as b
from research.full18.window_inverse_2026_12_22 import hull


def run():
    data=json.loads(b.SCORES.read_text())
    if data["hashes"]!=b.source_hashes() or Q(data["epsilon_mm"])!=b.EPS:
        raise ValueError("changed test suite")
    exact=hits=0
    for (meta,p,_,_),record in zip(b.subjects(),data["records"],strict=True):
        if record["point_hash"]!=meta["point_hash"]:
            raise ValueError("changed drawing")
        proved=[]
        for k,z in record["trials"].items():
            if z["witness"]:
                b._test(p,z["witness"])
                if z["witness"]["count"]!=int(k):
                    raise ArithmeticError("different active count")
                proved.append(int(k))
        hi=min(proved,default=None)
        no=hull.exclude(p,b.EPS)
        lo=1
        if no:
            if not hull.verify(p,b.EPS,no):
                raise ArithmeticError("bad exclusion")
            lo=2
        if hi and hi<lo:
            raise ArithmeticError("inconsistent bounds")
        print(meta["subject"],lo,hi)
        hits+=int(hi is not None)
        exact+=int(hi==lo)
    print("total",len(data["records"]),"verified",hits,"minimum",exact)


if __name__=="__main__":
    run()
