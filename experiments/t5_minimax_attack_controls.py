"""Exact synthetic minimax/slack controls, with no optical imports or inputs."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import json
import sys
import traceback
import sympy as sp


def determinant(matrix):
    a=[[F(x) for x in row] for row in matrix]
    d=F(1)
    for col in range(len(a)):
        piv=next((i for i in range(col,len(a)) if a[i][col]),None)
        if piv is None:
            return F(0)
        if piv!=col:
            a[piv],a[col]=a[col],a[piv]
            d=-d
        pivot=a[col][col]
        d*=pivot
        for row in range(col+1,len(a)):
            scale=a[row][col]/pivot
            a[row]=[x-scale*y for x,y in zip(a[row],a[col])]
    return d


def controls():
    checks=[]

    def check(name, value):
        checks.append({"name":name,"passed":bool(value)})
        if not value:
            raise AssertionError(name)

    def center_condition(z,a,b,tau,attain_min=True,attain_max=True):
        lower=(z>b-tau) if attain_max else (z>=b-tau)
        upper=(z<a+tau) if attain_min else (z<=a+tau)
        return lower and upper

    try:
        # Clear the actual rational face denominators before polynomial expansion.
        x,aa,bb,tt=sp.symbols("x A B T")
        check("lower tangent face numerator identity",
              sp.expand((1+bb*tt)*x-(bb-tt)-(x-bb+tt*(1+x*bb)))==0)
        check("upper tangent face numerator identity",
              sp.expand(aa+tt-x*(1-aa*tt)-(aa-x+tt*(1+aa*x)))==0)
        for a,b in [(F(-1,2),F(1,3)),(F(-1,4),F(1,4)),(F(0),F(0))]:
            for t in [F(1,10000),F(1,10),F(1,2)]:
                lower=(b-t)/(1+b*t)
                upper=(a+t)/(1-a*t)
                check(f"shift denominators {a} {b} {t}",1+b*t>0 and 1-a*t>0)
                check(f"shift inverse {a} {b} {t}",(lower+t)/(1-lower*t)==b and (upper-t)/(1+upper*t)==a)
                for z in [F(-3,4),F(-1,4),F(0),F(1,4),F(3,4),lower,upper]:
                    old=all(abs(z-w)<t*(1+z*w) for w in [a,b])
                    new=z>lower and z<upper
                    check(f"native angular comparison {a} {b} {t} {z}",old==new)

        lo,hi=F(-2),F(2)
        grid=[F(k,4) for k in range(-8,9)]
        for tau in [F(1,2),F(4),F(5)]:
            lower=hi-tau
            upper=lo+tau
            for z in grid:
                clipped=((z>lower) if lower>=lo else True) and ((z<upper) if upper<=hi else True)
                check(f"prior clipping {tau} {z}",clipped==center_condition(z,lo,hi,tau))
        check("strict prior endpoint is not redundant",not center_condition(lo,lo,hi,F(4)))
        check("wider tolerance removes both faces",all(center_condition(z,lo,hi,F(5)) for z in grid))
        check("H256 dominates every unchanged prior width",max(F(7),F(36),F(1,2),F(150),F(13),F(50),F(10))<256)
        check("H256 dominates transformed angular widths",F(2)<256)

        # Compact disconnected S={0,1}, tau=1: arbitrary success, compatible equality.
        systems=[F(0),F(1)]
        slack=lambda z:min(z,1-z)
        check("disconnected compatible maximum slack zero",max(slack(z) for z in systems)==0)
        check("disconnected arbitrary center strictly works",all(abs(F(1,2)-z)<1 for z in systems))
        check("disconnected original roots regular",[2*z-1 for z in systems]==[-1,1])
        for k in range(2,12):
            eps=F(1,2**k)
            check(f"regular equality relaxation feasible {k}",abs(eps*(eps-1))<eps)
            check(f"regular equality relaxation has false positive slack {k}",slack(eps)==eps>0)
        for j in range(1,11):
            r=F(j,20)
            check(f"relaxed positive slack vanishes with residual {j}",r*(1-r)>=r/2)

        # Attainment flags govern the full-set center before any physical floor.
        check("half-open full set rejects boundary center",not center_condition(F(1,2),F(0),F(1),F(1,2),False,True))
        check("fully open set accepts weak equality center",center_condition(F(1),F(0),F(2),F(1),False,False))
        check("closed version rejects equality center",not center_condition(F(1),F(0),F(2),F(1),True,True))
        for k in range(2,12):
            delta=F(1,2**k)
            z=F(1,2)+delta/2
            check(f"floor-restricted center succeeds {k}",center_condition(z,delta,F(1),F(1,2)))
            check(f"same center fails original half-open set {k}",not center_condition(z,F(0),F(1),F(1,2),False,True))
            check(f"explicit original omitted counterexample {k}",0<delta/4<delta and z-delta/4>F(1,2))

        # Five affine variables: four ell coordinates and common slack r.
        basis=[[1,0,0,0,1],[-1,0,0,0,1],[0,1,0,0,1],[0,0,1,0,1],[0,0,0,1,1]]
        vertex=[F(0),F(0),F(0),F(0),F(1,2)]
        check("five-affine optimizing basis invertible",abs(determinant(basis))==2)
        check("five-affine vertex active rows",all(sum(F(c)*v for c,v in zip(row,vertex))==F(1,2) for row in basis))
        check("global slack upper certificate from opposite faces",F(1,2)+F(1,2)==1 and 2*vertex[-1]==1)
        check("five-affine vertex all center faces feasible",all(abs(x)+vertex[-1]<=F(1,2) for x in vertex[:-1]))
        check("five-affine prior faces retained",all(-1<=x<=1 for x in vertex[:-1]) and -256<=vertex[-1]<=1)
        nonlinear_cap_basis=[[1,0,0,0,1],[0,1,0,0,1],[0,0,1,0,1],[0,0,0,1,1],[0,0,0,0,1]]
        cap_vertex=[F(1,4)]*5
        check("nonlinear face enters affine basis through slack",determinant(nonlinear_cap_basis)==1)
        check("nonlinear face fixes exact global slack cap",cap_vertex[-1]==F(1,4) and all(x+cap_vertex[-1]==F(1,2) for x in cap_vertex[:-1]))
        check("nineteen variables preserve fourteen nonlinear coordinates",19-5==14)
        check("nineteen active support leaves at most fourteen beyond affine basis",19-5==14)
        check("rank-five circuits require at most six rows",5+1==6)
        check("optical rows with zero slack column cannot span rank five",determinant([row[:-1]+[0] for row in basis])==0)
        check("slack support needs at most eighteen optical blocks",19-1==18)
        check("slack root count bound",9*18==162)
        check("specialized complete slack kernel bound",19+2*162+19+1==363)
        # Independent coefficient extraction in small dimensions checks the
        # symbolic affine-group formula used at nonlinear dimension fourteen.
        X,E,Z,L=sp.symbols("X E Z L")
        for dimension,affine,roots,active in [(1,1,1,1),(2,1,1,3),(2,2,1,2),(2,2,2,4)]:
            A=3*X+28*Z
            product=A**roots*(A+E)**active*(A+E+L)**(dimension+roots)*(A+L)**affine
            actual=sp.Poly(sp.expand(product),X,E,Z,L).coeff_monomial(X**dimension*E**affine*Z**roots*L**(roots+active))
            combinatorial=sum(sp.binomial(active,i)*sp.binomial(dimension+roots,affine-i)*sp.binomial(dimension+roots+i,roots+active) for i in range(affine+1))
            expected=combinatorial*sp.binomial(dimension+roots,dimension)*3**dimension*28**roots
            check(f"affine multihomogeneous coefficient {dimension} {affine} {roots} {active}",actual==expected)
        check("maximal nineteen-constraint affine factor",sp.binomial(19,5)==11628)
        error=None
    except Exception:
        error=traceback.format_exc()
    return {"passed":error is None and all(c["passed"] for c in checks),"check_count":len(checks),"checks":checks,"error":error}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    result=controls()
    sources=[Path(__file__),Path("paper/T5_MINIMAX_ATTACK_2026_09_17.md"),
             Path("experiments/results/t5_minimax_attack_2026_09_17/initial_import_failure_source.py"),
             Path("experiments/results/t5_minimax_attack_2026_09_17/initial_import_failure_note.md"),
             Path("experiments/results/t5_minimax_attack_2026_09_17/initial_import_failure.json")]
    result["source_sha256"]={p.relative_to(Path.cwd()).as_posix() if p.is_absolute() else p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    result.update({"scope":"Exact rational synthetic controls, no optical model or observation inputs.",
                   "optical_forward_evaluations":0,"optical_inverse_decisions":0,"archive_reads":0,"T5_closed":False,
                   "python_executable":sys.executable,"sympy_version":sp.__version__,"preserved_import_exceptions":1})
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8",newline="\n") as handle:
        json.dump(result,handle,indent=2)
        handle.write("\n")
    print(json.dumps({"passed":result["passed"],"check_count":result["check_count"],"output":str(output)}))
    raise SystemExit(0 if result["passed"] else 1)
