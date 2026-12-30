"""Algebraic compatibility of unordered position and local graph records.

Each row is {"x":..., "y":..., "axis":0, "jet":[slope,second/2,...]}.
An empty jet requests only the position. Components may be rational scalars
or closed pairs [lo,hi]. A graph row requires nonzero derivative of the
independent coordinate at the anchor. One scanner, rate vector, registration
and three slope magnitudes are shared, with independent local orientations.
A SAT result does not guarantee one trajectory visiting the anchors.
"""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from . import jets as j


def _band(b,value):
    if isinstance(value,(tuple,list)):
        if len(value)!=2:
            raise ValueError("expected closed interval")
        lo,hi=map(Q,value)
        if lo>hi:
            raise ValueError("inverted interval")
        t=b.variable()
        b.test(f"(and (<= {j._expr(lo)} {t.name}) (<= {t.name} {j._expr(hi)}))")
        return t
    return Q(value)


def compile_records(records,count,*,fixed=None,model=False):
    records=list(records)
    if not records or type(count)!=int or count not in (1,2,3):
        raise ValueError("nonempty records, active count 1, 2 or 3 required")
    b=j._NRA()
    p={key:b.variable(key) for key in j.PARAMETERS+("cx","cy")}
    named=p.copy()
    j._prior(b,p,count)
    if any(row.get("jet",()) for row in records):
        # The scale of relative rates is arbitrary. Normalize the infinity
        # norm only. No clock, individual exposure or elapsed phase required.
        b.test("(and "+" ".join(f"(<= (- 1) w{i}) (<= w{i} 1)" for i in (1,2,3))+")")
        b.test("(or "+" ".join(f"(= w{i} (- 1)) (= w{i} 1)" for i in (1,2,3))+")")
    for idx,row in enumerate(records):
        axis=row.get("axis",0)
        if type(axis)!=int or axis not in (0,1):
            raise ValueError("graph axis must be 0 or 1")
        q=p.copy()
        if idx:
            for tag in ("1","2","3"):
                a,b0="a"+tag,"b"+tag
                for key in (a,b0):
                    name=f"{key}_at_{idx}"
                    named[name]=q[key]=b.variable(name)
                sq=q[a]*q[a]+q[b0]*q[b0]
                b.test(f"(= {sq.name} (+ (* {a} {a}) (* {b0} {b0})))")
        coeff=row.get("jet",())
        if not isinstance(coeff,(tuple,list)):
            raise ValueError("jet must be a list")
        m=len(coeff)
        x,y=j._rays(q,m)
        for label,coord in (("x",x),("y",y)):
            observed=_band(b,row[label])
            b.test(f"(= (+ {j._expr(coord.c[0])} c{label}) {j._expr(observed)})")
        if not m:
            continue
        u,v=(x,y) if axis==0 else (y,x)
        b.test(f"(not (= {j._expr(u.c[1])} 0))")
        powers=list(j._power_columns(u,m))
        jet=[_band(b,entry) for entry in coeff]
        for i in range(1,m+1):
            expected=sum(col[i]*z for col,z in zip(powers[:i],jet[:i]))
            b.test(f"(= {j._expr(v.c[i])} {j._expr(expected)})")
    if fixed is not None:
        for name,value in fixed.items():
            if name not in named:
                raise ValueError(f"unknown parameter {name}")
            b.test(f"(= {name} {j._expr(value)})")
    b.lines.append("(check-sat)")
    if model:
        b.lines.append("(get-value ("+" ".join(named)+"))")
    return "\n".join(b.lines)+"\n"


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records",type=Path,help="array of graph records")
    ap.add_argument("--count",type=int,required=True,choices=(1,2,3))
    ap.add_argument("--model",action="store_true")
    ap.add_argument("--budget-ms",type=int,help="send to the optional isolated Z3 backend")
    opts=ap.parse_args()
    if opts.model and opts.budget_ms is not None:
        ap.error("use --model only when emitting the formula without --budget-ms")
    rows=json.loads(opts.records.read_text(encoding="utf-8"),parse_float=Q)
    query=compile_records(rows,opts.count,model=opts.model)
    if opts.budget_ms is None:
        print(query,end="")
    else:
        from research.full18.window_inverse_2026_12_22 import smt
        print(json.dumps(smt._run(query,opts.budget_ms),indent=2))
