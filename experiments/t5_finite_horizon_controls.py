"""Exact synthetic controls for finite-horizon route limits; no optical code."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/t5_horizon_2026_09_17/controls.json"


def main():
    if OUT.exists():
        raise FileExistsError("Preserve the frozen horizon report")
    checks = []

    def check(name, value):
        checks.append(dict(name=name, passed=bool(value)))

    x, y, X, Y = sp.symbols("x y X Y")
    outputs = [x]
    for _ in range(4):
        outputs.append(sp.expand(outputs[-1].subs({x:x*y+1}, simultaneous=True)))
    reference = [item.subs({x:0,y:0}) for item in outputs]
    fixed = [sp.expand(item-ref) for item,ref in zip(outputs,reference)]
    check("reference outputs 0 then constant1", reference == [0,1,1,1,1])
    check("first fixed difference", fixed[0] == x)
    check("second fixed difference", fixed[1] == x*y)
    check("third fixed difference", fixed[2] == x*y*y+y)
    J0 = sp.groebner(fixed[:1], x, y)
    J1 = sp.groebner(fixed[:2], x, y)
    J2 = sp.groebner(fixed[:3], x, y)
    check("fixed reference has first plateau", list(J0) == list(J1) == [x])
    check("next fixed generator not in plateau ideal", J1.reduce(fixed[2])[1] == y)
    check("fixed ideal later expands to point", list(J2) == [x,y])
    paired = [sp.expand(item-item.subs({x:X,y:Y}, simultaneous=True)) for item in outputs]
    ideals = [sp.groebner(paired[:k+1], x, y, X, Y) for k in range(4)]
    check("paired first extension is strict", ideals[0].reduce(paired[1])[1] != 0)
    check("paired second extension is strict", ideals[1].reduce(paired[2])[1] != 0)
    check("paired ideal equals diagonal", list(ideals[2]) == [x-X,y-Y])
    check("paired third extension stabilizes", list(ideals[2]) == list(ideals[3]))
    for k,generator in enumerate(paired[:3]):
        pulled = sp.expand(generator.subs({x:x*y+1,X:X*Y+1}, simultaneous=True))
        check(f"paired generator{k} pullback equals next", sp.expand(pulled-paired[k+1]) == 0)
        check(f"paired generator{k} pullback in stable ideal", ideals[2].reduce(pulled)[1] == 0)
    C,S,u,v = sp.symbols("C S u v")
    un,vn = C*u-S*v,S*u+C*v
    check("synthetic rotation preserves norm polynomially",
          sp.expand(un*un+vn*vn-(C*C+S*S)*(u*u+v*v)) == 0)
    check("prefix root margin stronger than four fifths", F(3,4) > F(4,5)**2)
    rows = []
    for K in (0,1,2,3,7,19,199,999):
        p = 12*(K+1)+1
        later = (p-1)//2
        check(f"K{K} odd period", p % 2 == 1 and p >= 13)
        check(f"K{K} prefix phase below sixthpi", F(2*K,p) < F(1,6))
        check(f"K{K} later differing index outside prefix", later > K)
        check(f"K{K} later phase equals pi minus pi overp", F(2*later,p) == 1-F(1,p))
        check(f"K{K} later phase has negative cosine", F(1,2) < F(2*later,p) < 1)
        check(f"K{K} no quarter-period integer sample", p % 2 != 0)
        rows.append(dict(prefix_last_index=K, period=p, differing_index=later))
    check("parameter separation remains one independently of horizon", F(2)-F(1) == 1 > 2*F(1,1000))
    sources = ("experiments/t5_finite_horizon_controls.py", "paper/T5_FINITE_HORIZON_2026_09_17.md")
    report = dict(passed=all(row["passed"] for row in checks), check_count=len(checks),
                  checks=checks, synthetic_period_controls=rows,
                  source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                  optical_evaluations=0, optical_inverse_decisions=0, archive_inputs=0,
                  scope="Exact synthetic polynomial/parity controls and analytic route audit; no optical realization claimed",
                  optical_horizon_certified=False, T5_closed=False)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print(json.dumps({key:report[key] for key in ("passed","check_count","optical_evaluations","T5_closed")}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
