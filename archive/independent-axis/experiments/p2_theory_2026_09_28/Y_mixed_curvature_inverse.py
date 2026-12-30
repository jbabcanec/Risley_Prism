"""Exact mixed-jet replacement for the isolated last-prism fifth coefficient.

Symbolic identities and outward integer interval continuum proof only.
No scan, solver trial, nominal optical trajectory, or statistical argument.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import time
import sympy as sp

import T_scale_invariant_inverse as base

I = base.Interval
WEIGHTS = (Q(1), Q(3, 20), Q(3, 10))


def curvature_identity():
    """Independent free-jet chain rule, including both curvature corrections."""
    z1, z2, b1, b2, a1, a2 = sp.symbols("z1 z2 b1 b2 a1 a2")
    azz, azb, abb, bzz, bzb, bbb, zzz, zzb, zbb = sp.symbols(
        "azz azb abb bzz bzb bbb zzz zzb zbb")
    J = sp.Matrix([[z1, z2], [b1, b2]])
    det = z1*b2-z2*b1
    inverse = sp.Matrix([[b2, -z2], [-b1, z1]])/det
    assert sp.simplify(J*inverse-sp.eye(2)) == sp.zeros(2)
    w = inverse*sp.Matrix([0, 1])
    Ha = sp.Matrix([[azz, azb], [azb, abb]])
    Hb = sp.Matrix([[bzz, bzb], [bzb, bbb]])
    Hz = sp.Matrix([[zzz, zzb], [zzb, zbb]])
    slope = sp.Matrix([[a1, a2]])*inverse
    acceleration = -inverse*sp.Matrix([(w.T*Hz*w)[0], (w.T*Hb*w)[0]])
    actual = (w.T*Ha*w)[0]+(sp.Matrix([[a1, a2]])*acceleration)[0]
    corrected = (w.T*(Ha-slope[0]*Hz-slope[1]*Hb)*w)[0]
    assert sp.factor(actual-corrected) == 0
    # Change of parameter along a fixed-z curve, before inserting optical jets.
    d, A, f1T, f1TT, f2T, f2TT, f3 = sp.symbols("d A f1T f1TT f2T f2TT f3")
    t_b = 1/(d*A**2*f2T)
    t_bb = -f2TT/(d**2*A**4*f2T**3)
    lhs = d*A**3*f3*(d*A*f1TT*t_b**2+d*A*f1T*t_bb)
    rhs = f3*(f1TT*f2T-f1T*f2TT)/f2T**3
    assert sp.factor(lhs-rhs) == 0
    return True


def derive():
    f, _ = base.derive()
    F, T, r = variables = sp.symbols("F T r", real=True)
    fixed_glass = F*(F+2)*T/((F+1)*(1+T*T))

    def D(expr):
        return sp.factor(sp.diff(expr, T) + fixed_glass*sp.diff(expr, F))

    a1, a2, b1, b2 = D(f[1]), D(D(f[1])), D(f[2]), D(D(f[2]))
    curvature = sp.factor(f[3]*(a2*b1-a1*b2)/b1**3)
    normal = {T: 0, r: 0}
    normal_curvature = 6*(F+2)*(F*F+F+1)/((F+1)*(3*F+4)**2)
    assert sp.factor(curvature.subs(normal)-normal_curvature) == 0
    inverse_slope = 1/sp.diff(normal_curvature, F).subs(F, sp.Rational(7, 20))
    assert inverse_slope.is_Rational and inverse_slope < 0
    preconditioner = ((Q(inverse_slope), 0, 0),
                      (0, Q(1, 3), Q(1, 6)), (0, 0, Q(2, 5)))
    kcore = [sp.factor(sp.diff(curvature, x)) for x in variables]
    vcore = [sp.factor(sp.diff(f[2], x)-f[2]/2*(sp.diff(f[1], x)/f[1]
             + sp.diff(f[3], x)/f[3])) for x in variables]
    ucore = [sp.factor(int(x == r)+r/2*(sp.diff(f[3], x)/f[3]
             - 3*sp.diff(f[1], x)/f[1])) for x in variables]
    expressions = [f[1], f[3], *kcore, *vcore, *ucore, b1, curvature]
    return base.compile_intervals(expressions), preconditioner, {
        "curvature": str(curvature), "normal_curvature": str(normal_curvature),
        "fixed_glass_derivative": str(fixed_glass),
        "f1_T": str(a1), "f1_TT": str(a2), "f2_T": str(b1), "f2_TT": str(b2)}


def check_box(evaluate, preconditioner, box):
    values = evaluate(*box)
    f1, f3 = values[:2]
    core = values[2:11]
    vg, ug = (f1*f3).sqrt().inv(), (f3/f1**3).sqrt()
    jac = [core[:3], [v*vg for v in core[3:6]], [v*ug for v in core[6:9]]]
    defect = [[I.lift(int(i == j))-sum(preconditioner[i][k]*jac[k][j]
                    for k in range(3)) for j in range(3)] for i in range(3)]
    norm = max(sum(defect[i][j].magnitude()*WEIGHTS[j]/WEIGHTS[i]
                   for j in range(3)) for i in range(3))
    return norm, (f1.lo > 0 and f3.lo > 0
                  and values[11].within(Q(7, 10), Q(11, 10)))


def prove(evaluate, preconditioner):
    root = base.make_root()
    widths = [b.hi-b.lo for b in root]
    stack, leaves, visited, worst = [(root, "")], [], 0, Q(0)
    while stack:
        box, path = stack.pop()
        visited += 1
        if visited > 100000:
            raise RuntimeError("INCONCLUSIVE: budget exhausted; not a proof")
        try:
            norm, extras = check_box(evaluate, preconditioner, box)
        except (ValueError, ZeroDivisionError):
            norm, extras = Q(1000), False
        if norm < Q(9, 10) and extras:
            leaves.append({"path": path, "norm_upper": str(norm)})
            worst = max(worst, norm)
        else:
            if len(path) >= 36:
                raise RuntimeError(f"INCONCLUSIVE: depth exhausted {path}: {float(norm)}")
            left, right = base.split(box, widths)
            stack.extend(((right, path+"1"), (left, path+"0")))
    paths = sorted(leaf["path"] for leaf in leaves)
    assert len(set(paths)) == len(paths)
    assert all(not b.startswith(a) for a, b in zip(paths, paths[1:]))
    assert sum(Q(1, 2**len(p)) for p in paths) == 1
    for leaf in leaves:
        box = root
        for bit in leaf["path"]:
            box = base.split(box, widths)[int(bit)]
        norm, extras = check_box(evaluate, preconditioner, box)
        assert norm == Q(leaf["norm_upper"]) and norm < Q(9, 10) and extras
    return leaves, visited, worst


def main():
    started = time.perf_counter()
    base.elementary_checks()
    assert curvature_identity()
    evaluate, preconditioner, identities = derive()
    print("Symbolic derivation complete", flush=True)
    leaves, visited, worst = prove(evaluate, preconditioner)
    result = {"status": "PROVED", "domain": [[str(x) for x in b] for b in base.DOMAIN],
              "weights": list(map(str, WEIGHTS)),
              "preconditioner": [list(map(str, row)) for row in preconditioner],
              "declared_contraction": "9/10", "contraction_upper": str(worst),
              "contraction_display_only": float(worst), "leaves": len(leaves),
              "visited": visited, "coverage_replayed": True, "identities": identities,
              "free_jet_chain_rule_verified": True,
              "certificate": leaves, "seconds_display_only": time.perf_counter()-started,
              "scope": "Mixed normalized shape jets, NOT a 200-sample theorem or Lean"}
    path = Path("experiments/results/p3_broad_2026_09_30/mixed_curvature_inverse.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "leaves", "visited",
         "contraction_display_only", "coverage_replayed", "seconds_display_only")}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
