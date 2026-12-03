"""Exact symbolic/scalar controls for cubic glass/wedge compensation.

No optical imports, trajectories, inverse decisions, or archive inputs.
Existing reports are never overwritten. All arithmetic assertions are exact.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import ast
import hashlib
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
BINDINGS = (
    "experiments/regular_cubic_noise_controls.py",
    "paper/REGULAR_CUBIC_NOISE_2026_09_17.md",
    "paper/OUTSIDE_OBSERVABILITY_2026_09_17.md",
    "risley_lattice/model.py",
)


def export(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {key: export(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [export(item) for item in value]
    return value


def constant_expression(node):
    """Read only the literal arithmetic forming LO/HI; execute no model code."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [constant_expression(item) for item in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -constant_expression(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = constant_expression(node.left), constant_expression(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Mult):
            return left * right
    raise ValueError(f"Not a permitted literal prior expression: {ast.dump(node)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/results/regular_attack_2026_09_17/cubic_noise_controls.json")
    args = parser.parse_args()
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Frozen report exists: {output}")
    checks = []

    def check(name, condition, kind="rational"):
        checks.append(dict(name=name, kind=kind, passed=bool(condition)))

    n, s, c, chi = sp.symbols("n s c chi")
    root_relations = sp.groebner((c*c+s*s-1, chi*chi+n*n*s*s-1), c, chi, s, n)
    u = s*(n*c-chi)
    v = n*s*s+c*chi
    sd = -s/(n-1)
    cd = s*s/((n-1)*c)
    chid = n*s*s/((n-1)*chi)
    derivative = sd*(n*c-chi)+s*(c+n*cd-chid)
    cubic = -s**3*(n+1)/(c+chi)*(1+n*s*s/(c*chi))

    def identity(name, expression):
        numerator = sp.together(expression).as_numer_denom()[0]
        remainder = root_relations.reduce(sp.expand(numerator))[1]
        check(name, remainder == 0, "polynomial_modulo_root_equations")

    identity("exact compensated derivative equals cubic formula", derivative-cubic)
    identity("first outgoing direction is exactly unit", u*u+v*v-1)
    identity("tangential Snell identity", c*u+s*v-n*s)
    identity("positive transmitted root identity", c*v-s*u-chi)
    identity("normal cosine derivative preserves root", 2*c*cd+2*s*sd)
    identity("transmitted root derivative preserves root", 2*chi*chid+2*n*s*s+2*n*n*s*sd)
    identity("paraxial compensation invariant is constant", s+(n-1)*sd)

    prior_tree = ast.parse((ROOT / "risley_lattice/model.py").read_text(encoding="utf-8"))
    priors = {}
    for node in prior_tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("LO", "HI"):
                    priors[target.id] = constant_expression(node.value.args[0])
    check("both original eighteen-coordinate prior arrays read literally", set(priors) == {"LO", "HI"} and all(len(p) == 18 for p in priors.values()), "source_literal")
    lower, upper = F(priors["LO"][9]), F(priors["HI"][9])
    delta, threshold = F(3, 1000), F(7, 4)
    check("all three glass priors equal", all(F(priors["LO"][i]) == lower and F(priors["HI"][i]) == upper for i in (9, 10, 11)), "source_literal")
    check("rational outer index envelope contains binary64 endpoints", F(13, 10) <= lower < upper <= F(181, 100))
    check("positive branch of direction rule preserves complete index interval", lower <= lower+delta and threshold+delta <= upper)
    check("negative branch of direction rule preserves complete index interval", lower <= threshold-delta and upper-delta <= upper)
    check("decreasing path amplitude factor bounded", (threshold-1)/(threshold-1-delta) == F(250, 249))
    check("increasing path amplitude ratio at least100over101", (lower-1)/(lower-1+delta) >= F(100, 101))
    rad_cap = F(9, 10)*F(11, 630)
    s_cap = F(2, 125)
    check("initial nine tenths degree sine amplitude cap", rad_cap == F(11, 700))
    check("entire index path sine amplitude below cap", rad_cap*F(250, 249) < s_cap)
    check("one degree sine lower bound exceeds path amplitude", F(1, 60)-F(11, 630)**3/6 > s_cap)
    check("positive wedge stays above forty nine hundredths degrees", F(100, 101)*F(1, 2)*(1-rad_cap**2/6) > F(49, 100))
    check("changed and downstream wedges inside original signed prior", all(F(priors["LO"][i]) <= -2 and F(priors["HI"][i]) >= 2 for i in (3, 4, 5)), "source_literal")
    check("centered vertical source lies in original prior", all(F(priors["LO"][i]) <= 0 <= F(priors["HI"][i]) for i in (14, 15, 16, 17)), "source_literal")
    check("distinct nonzero witness speeds allowed", all(F(priors["LO"][i]) <= i+1 <= F(priors["HI"][i]) for i in range(3)), "source_literal")
    root_lower, n_upper = F(99, 100), F(181, 100)
    check("normal root strictly above lower bound", 1-s_cap*s_cap > root_lower**2)
    check("transmitted root strictly above lower bound", 1-n_upper*n_upper*s_cap*s_cap > root_lower**2)
    cubic_factor = (n_upper+1)/(2*root_lower)*(1+n_upper*s_cap*s_cap/root_lower**2)
    check("exact cubic coefficient below three halves", cubic_factor < F(3, 2))
    check("slope derivative cap valid on horizontal half interval", F(125, 64)**2*F(3, 4)**3 > 1)
    check("old root direction and denominator margins remain strict", F(281, 350) > F(4, 5) and F(283, 288) > F(49, 50))
    U, V = F(1), F(15)*F(125, 64)
    stages = []
    expected = (
        (F(159025, 4704), F(57068213, 903168), F(21, 20)),
        (F(1529440685, 22127616), F(47948497487161, 106212556800), F(441, 400)),
    )
    for i, ((E, G), (want_W, want_V, want_U)) in enumerate(zip(((20, 15), (32, 200)), expected), 2):
        W = F(50, 49)*(V+(3+F(E, 24))*U)
        new_V = F(197, 192)*W+(G+F(E, 24))*F(9, 5)*U
        new_U = F(21, 20)*U
        check(f"stage{i} exit-position coefficient", W == want_W)
        check(f"stage{i} next-position coefficient", new_V == want_V)
        check(f"stage{i} direction coefficient", new_U == want_U)
        stages.append(dict(stage=i, E=E, G=G, input_U=U, input_V=V, W=W, output_U=new_U, output_V=new_V))
        U, V = new_U, new_V
    du = F(3, 2)*s_cap**3*delta
    bound = V*du
    check("final transfer coefficient below452", V < 452)
    check("exact output difference bound", bound == F(47948497487161, 5762400000000000000))
    check("quoted outward decimal upper bound", bound < F(8322, 10**9))
    check("clean endpoint ideal deterministic budget sufficient", bound < F(1, 100000))
    check("midpoint deterministic budget is half difference", bound/2 < F(4161, 10**9))
    check("native arbitrary-estimator floor exceeds strict target", delta/2 == F(3, 2000) > F(1, 1000))
    check("native floor also exceeds binary64 target", delta/2 > F(0.001))
    report = dict(schema_version=1, passed=all(row["passed"] for row in checks),
                  checks_passed=sum(row["passed"] for row in checks), checks=checks,
                  source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in BINDINGS},
                  optical_forward_evaluations=0, optical_inverse_decisions=0, archive_reads=0,
                  controls_scope="Exact symbolic identities and rational theorem constants, no physical trajectory",
                  proof_status="Analytic derivation and independent review; not full Lean formalization",
                  original_index_endpoints=[lower, upper], compensated_index_change=delta,
                  path_sine_amplitude_cap=s_cap, exact_cubic_factor_upper=cubic_factor,
                  stages=stages, final_transfer_coefficient=V, first_momentum_difference_upper=du,
                  exact_all_time_position_difference_upper=bound,
                  native_minimax_error_lower=delta/2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(export(report), handle, indent=2)
        handle.write("\n")
    print(json.dumps(dict(report=str(output), passed=report["passed"], checks_passed=report["checks_passed"], checks_total=len(checks))))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
