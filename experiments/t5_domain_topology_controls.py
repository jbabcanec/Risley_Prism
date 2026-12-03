"""Symbolic derivative/homotopy and synthetic-fiber controls; no optical calls."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/t5_domain_topology_2026_09_17/controls_corrected.json"


def main():
    if OUT.exists():
        raise FileExistsError("Preserve the frozen topology control report")
    checks = []

    def check(name, condition):
        checks.append(dict(name=name, passed=bool(condition)))

    m, x, B = sp.symbols("m x B", real=True)
    h = (x + m * B) / sp.sqrt(1 + m * m)
    check("exact transmitted derivative identity",
          sp.simplify(sp.diff(h, m) - (B-m*x)/(1+m*m)**sp.Rational(3, 2)) == 0)
    check("transmission interval contains zero", h.subs(m, 0) == x)
    check("strict derivative margin", F(4, 5)-F(1, 3) == F(7, 15) > 0)
    a, c, s = sp.symbols("a c s", real=True)
    mx = a*c/sp.sqrt(1+a*a*s*s)
    my = a*s/sp.sqrt(1+a*a*c*c)
    check("x projected slope derivative",
          sp.simplify(sp.diff(mx, a)-c/(1+a*a*s*s)**sp.Rational(3, 2)) == 0)
    check("y projected slope derivative",
          sp.simplify(sp.diff(my, a)-s/(1+a*a*c*c)**sp.Rational(3, 2)) == 0)
    check("both slope endpoints flatten", mx.subs(a, 0) == my.subs(a, 0) == 0)
    check("zero primary component retained", mx.subs(c, 0) == my.subs(s, 0) == 0)
    check("negative wedge reverses both slopes",
          sp.simplify(mx.subs(a, -a)+mx) == sp.simplify(my.subs(a, -a)+my) == 0)
    lam = sp.symbols("lam", real=True)
    a1, a2, a3 = sp.symbols("a1 a2 a3", real=True)
    stages = [sp.Matrix([a1, a2, (1-lam)*a3]),
              sp.Matrix([a1, (1-lam)*a2, 0]),
              sp.Matrix([(1-lam)*a1, 0, 0])]
    check("homotopy starts at original wedges", stages[0].subs(lam, 0) == sp.Matrix([a1, a2, a3]))
    check("homotopy first join continuous", stages[0].subs(lam, 1) == stages[1].subs(lam, 0))
    check("homotopy second join continuous", stages[1].subs(lam, 1) == stages[2].subs(lam, 0))
    check("homotopy ends at all flat", stages[2].subs(lam, 1) == sp.zeros(3, 1))
    check("all stages fix flat set", all(stage.subs({a1:0, a2:0, a3:0}) == sp.zeros(3, 1) for stage in stages))
    check("homotopy fixes upstream coordinates at stage one", stages[0][:2] == [a1, a2])
    check("homotopy fixes upstream coordinate at stage two", stages[1][0] == a1)
    y = sp.symbols("y", real=True)
    H = sp.Matrix([x*(x-1), x*y])
    determinant = sp.expand(H.jacobian([x, y]).det())
    check("synthetic determinant", sp.expand(determinant-x*(2*x-1)) == 0)
    check("synthetic entire singular component shares a value", H.subs(x, 0) == sp.zeros(2, 1))
    check("synthetic isolated candidate shares that value", H.subs({x:1, y:0}) == sp.zeros(2, 1))
    check("synthetic isolated candidate is regular", determinant.subs(x, 1) == 1)
    check("synthetic critical component has rank loss", determinant.subs(x, 0) == 0)
    check("connected domain can have two regular candidates", sp.solve(x*x-1, x) == [-1, 1] and all(2*r != 0 for r in (-1, 1)))
    sources = ["paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md", "experiments/t5_domain_topology_controls.py",
               "paper/GLOBAL_OPTICAL_MARGINS.md", "paper/ATTACK_PRIOR_MARGINS_2026_09_17.md",
               "paper/RAY_TRANSFER_ELIMINATION.md", "experiments/local_identifiability_audit.py",
               "risley_lattice/fmodel.py"]
    report = dict(passed=all(item["passed"] for item in checks), check_count=len(checks), checks=checks,
                  source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                  optical_evaluations=0, optical_inverse_decisions=0, archive_inputs=0,
                  scope="Symbolic one-prism identities, homotopy endpoints and synthetic polynomial barriers; not an optical rank or recovery test.",
                  ideal_grid_rank_transfer_performed=False, T5_closed=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key:report[key] for key in ("passed", "check_count", "optical_evaluations", "T5_closed")}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
