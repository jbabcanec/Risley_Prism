"""A necessary polynomial test for a finite noisy image, without a turn cap.

The scanner and one short rotation per active slot are global. Each mark
chooses an independent anchor and one of two directions along its local
trajectory. At most one 18-parameter ray graph occurs in the formula,
regardless of the number of marks or the depth. See local.md.
"""
from fractions import Fraction as Q
from pathlib import Path
import json,argparse
from research.full18.geometric_inverse_2026_12_22 import algebraic as A
from research.full18.window_inverse_2026_12_22 import inverse, equations as E, smt


def _d2(x,y,u,v):
    return E._norm(f"(- {x} {u})",f"(- {y} {v})")


def _real(g):
    return A._bind(g.variables)


def _near(x,y,u,v,eps):
    return f"(<= {_d2(x,y,u,v)} {E.lit(eps*eps)})"


def _bind_bits(bits):
    return " ".join(f"({b} Bool)" for b in bits)


def compile_smt(points,eps,depth=3,ceiling=2,*,fixed=None):
    """Emit an outer test. UNSAT rules out every scanner through ceiling.

    Optional fixed global variables are for checking restricted experiments.
    They narrow the tested class. The default covers the entire optical prior.
    """
    p,e,_=inverse._setup(points,eps)
    if type(depth)!=int or depth<0 or type(ceiling)!=int or ceiling not in (1,2):
        raise ValueError("choose nonnegative depth and ceiling one or two")
    N=1<<depth
    g,home=A._hardware(ceiling)
    loc=E._Graph()
    seg=E._Graph()
    rho=g.interval("rho2",0,1)
    steps=[]
    hit=[]
    for i in range(1,4):
        c,s=g.pair(f"step{i}")
        g.rules.append(f"(= {E._norm(c,s)} 1)")
        powers=g.powers(f"d{i}_",(c,s),depth+1)
        # Every doubling stays on the central third of the circle. Thus
        # there is no winding hidden between the dyadic sample positions.
        g.rules.extend(f"(>= (* 2 {a}) 1)" for a,b in powers)
        d=g.var(f"chord2_{i}",_d2(*powers[-1],"1","0"))
        g.rules.extend([f"(<= {d} {rho})",f"(=> (= slope2_{i} 0) (= {d} 0))"])
        hit.append(f"(= {d} {rho})")
        steps.append(powers)
    g.rules.append(E._many("or",hit))
    if fixed is not None:
        for k,x in fixed.items():
            if k not in g.variables:
                raise ValueError("unknown hardware variable "+str(k))
            g.rules.append(f"(= {k} {E.lit(E.number(x))})")

    # The step power can range from zero to N inclusive.
    digits=[f"digit{j}" for j in range(depth+1)]
    valid=f"(or (not {digits[-1]}) "+E._many("and",[f"(not {b})" for b in digits[:-1]])+")"
    root=E._many("and",[f"(not {b})" for b in digits])
    signs=loc.switch("reverse")
    faces=[]
    for i,h in enumerate(home,1):
        xy=loc.pair(f"anchor{i}")
        r=f"slope2_{i}"
        loc.rules.extend([f"(= {E._norm(*xy)} {r})",
                          f"(<= {_d2(*xy,*h)} (* 4 {rho} {r}))"])
        for j,bit in enumerate(digits):
            c,s=steps[i-1][j]
            prod=E._mul(*xy,c,f"(ite {signs} (- {s}) {s})")
            xy=seg.pair(f"facePower{i}_{j}",[f"(ite {bit} {z} {a})" for z,a in zip(prod,xy)])
        faces.append(xy)
    x,y=E._spot(seg,faces)
    seg.rules.append(f"(ite {root} {_near(x,y,'targetX','targetY',e)} (tube {x} {y}))")
    probe=f"(exists ({_real(seg)})\n    "+E._many("and",seg.rules)+")"
    loc.rules.append(f"(forall ({_bind_bits(digits)}) (=> {valid} {probe}))")
    anchor=f"(exists ({_real(loc)} {_bind_bits(loc.booleans)})\n   "+E._many("and",loc.rules)+")"
    pts=[(E.lit(x),E.lit(y)) for x,y in p]
    targets=E._many("or",[f"(and (= px {x}) (= py {y}))" for x,y in pts])
    tube=E._many("or",[_near("px","py",x,y,e) for x,y in pts])
    return "\n".join(["(set-logic NRA)",
            f"(define-fun mark ((px Real) (py Real)) Bool {targets})",
            f"(define-fun tube ((px Real) (py Real)) Bool {tube})",
            *(f"(declare-fun {x} () Real)" for x in g.variables),
            *(f"(assert {r})" for r in g.rules),
            "(assert (forall ((targetX Real) (targetY Real))",
            f"  (=> (mark targetX targetY) {anchor})))","(check-sat)",""])


def decide(points,eps,depth=3,ceiling=2,budget_ms=1000,*,fixed=None):
    data=smt._run(compile_smt(points,eps,depth,ceiling,fixed=fixed),budget_ms)
    return dict(data,depth=depth,ceiling=ceiling,restricted=fixed is not None,
                interpretation="excludes tested class" if data["status"]=="UNSAT" else "inconclusive")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("--depth",type=int,default=3)
    ap.add_argument("--ceiling",type=int,default=2)
    ap.add_argument("--eps")
    ap.add_argument("--mm-per-pixel")
    ap.add_argument("--budget-ms",type=int)
    a=ap.parse_args()
    p,e,m=inverse.input_data(a.path,a.eps,a.mm_per_pixel)
    if a.budget_ms is None:
        print(compile_smt(p,e,a.depth,a.ceiling))
    else:
        print(json.dumps(decide(p,e,a.depth,a.ceiling,a.budget_ms),indent=2))
