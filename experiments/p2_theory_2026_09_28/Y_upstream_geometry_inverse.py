"""Exact global upstream inverse from mixed fourth-order shape jets.

All hardware varies on boxes. No physical samples or inverse-fit trials.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import time
import sympy as sp
import T_scale_invariant_inverse as base

I = base.Interval
DOMAIN = ((Q(3, 10), Q(401, 1000)), (Q(3, 10), Q(401, 1000)),
          (Q(2), Q(15)), (Q(3, 10), Q(401, 1000)),
          (Q(-21, 1000), Q(21, 1000)), (Q(-2), Q(2)), (Q(50), Q(200)))
WEIGHTS = (Q(1), Q(1), Q(50))
P = (-Q(7, 20)**3/Q(47, 20), -Q(27, 20)**2/3, Q(1))
CONTRACTION = Q(2, 3)


def compile7(expressions, variables):
    replacements, output = sp.cse(expressions, symbols=sp.numbered_symbols("v"))
    all_expr = [e for _, e in replacements]+output
    assert not any(e.atoms(sp.Float) for e in all_expr)
    constants = sorted({c for e in all_expr for c in e.atoms(sp.Rational)
                        if c.q != 1}, key=str)
    symbols = {c: sp.Symbol(f"C{i}") for i, c in enumerate(constants)}
    code = "def evaluate("+",".join(map(str, variables))+"):\n"
    code += "\n".join(" "+str(k)+" = "+sp.pycode(v.xreplace(symbols))
                       for k, v in replacements)
    code += "\n return ["+", ".join(sp.pycode(v.xreplace(symbols)) for v in output)+"]"
    ns = {str(symbols[c]): I.lift(Q(c)) for c in constants}
    exec(code, ns)
    return ns["evaluate"]


def derive():
    f, _ = base.derive()
    F, T0, r = sp.symbols("F T r", real=True)
    F1, F2, g, F3, T, q, d = vs = sp.symbols("F1 F2 g F3 T q d", real=True)
    H = 1+T*T

    def plate(f):
        n2 = ((f+1)**2+T*T)/H
        return (T/(f+1), n2/(f+1)**3,
                -3*n2*(n2-1)*T/(f+1)**5,
                -3*n2*(n2-1)/(f+1)**5+15*n2*(n2-1)**2*T*T/(f+1)**7)

    tau2, p2, pp2, ppp2 = plate(F2)
    tau3, p3, pp3, ppp3 = plate(F3)
    Q1, Q2 = q-2*g*T-3*tau2-3*tau3, q-g*T-3*tau3
    L = d+2*g+3*p2+3*p3
    R1 = L-T*Q1/(H*(F1+1))
    R2 = d+g+3*p3-T*Q2/(H*(F2+1))
    t1 = H*F1
    t2 = H*T*F1*(3*F1+2)/2
    t3 = f[3].subs(r, T0).subs({F: F1, T0: T})
    assert sp.factor(f[1].subs(r, T0).subs({F: F1, T0: T})-t1) == 0
    assert sp.factor(f[2].subs(r, T0).subs({F: F1, T0: T})-t2) == 0
    lam3 = sp.diff(f[3], r).subs({F: F1, T0: T})
    C3 = Q1*lam3+L*t3+3*(pp2+pp3)*t1*t2+(ppp2+ppp3)*t1**3/2
    # Factored elementary terms keep shared geometry without expanding a
    # large polynomial into thousands of terms before interval evaluation.
    lam1 = -F1*T/(F1+1)
    correction_q = sp.factor(2*(lam3-lam1*t3/t1)/t1**3)
    correction_plates = 6*(pp2+pp3)*t2/t1**2+ppp2+ppp3
    base_w = sp.factor(2*t3/t1**3-1)
    remainder = Q1*correction_q+correction_plates
    W = base_w+remainder/R1
    assert sp.factor(W-(2*C3/(t1**3*R1)-1)) == 0
    targets = (W, 3*p2+T/H*(2*Q2/(F2+1)-Q1/(F1+1)),
               g-T*Q2/(H*(F2+1)))
    normal_w = (F1+1)/F1**2 + 3*((F2+1)**-3-(F2+1)**-1
                      +(F3+1)**-3-(F3+1)**-1)/(d+2*g+3/(F2+1)+3/(F3+1))
    assert sp.factor(W.subs(T, 0)-normal_w) == 0
    assert sp.factor(targets[1].subs(T, 0)-3/(F2+1)) == 0
    assert sp.factor(targets[2].subs(T, 0)-g) == 0
    def w_derivative(x):
        remainder_x = (sp.diff(Q1, x)*correction_q
                       +Q1*sp.factor(sp.diff(correction_q, x))
                       +sp.factor(sp.diff(correction_plates, x)))
        return (sp.factor(sp.diff(base_w, x))+remainder_x/R1
                   -remainder*sp.factor(sp.diff(R1, x))/R1**2)
    jac = [w_derivative(x) for x in (F1, F2, g)]
    jac.extend(sp.factor(sp.diff(e, x)) for e in targets[1:] for x in (F1, F2, g))
    context_jac = [w_derivative(x) for x in (F3, T, q, d)]
    context_jac.extend(sp.factor(sp.diff(e, x)) for e in targets[1:]
                       for x in (F3, T, q, d))
    # Exact coupled formulas for the nonsingular upstream ray-state chart.
    lever = g+3*p2+T/H*(Q2/(F2+1)-Q1/(F1+1))
    assert sp.factor(lever-(R1-R2)) == 0
    return compile7([*jac, R1, R2, lever, *context_jac], vs), {
        "targets": list(map(str, targets)), "ray_lever_difference": str(lever),
        "normal_w": str(normal_w), "variables": list(map(str, vs))}


def split(box, widths):
    axis = max(range(len(box)), key=lambda i: Q(box[i].hi-box[i].lo, widths[i]))
    mid = (box[axis].lo+box[axis].hi)//2
    assert box[axis].lo < mid < box[axis].hi
    left, right = list(box), list(box)
    left[axis], right[axis] = I(box[axis].lo, mid), I(mid, box[axis].hi)
    return tuple(left), tuple(right)


def check(evaluate, box):
    v = evaluate(*box)
    defect = [[I.lift(int(i == j))-P[i]*v[3*i+j] for j in range(3)] for i in range(3)]
    norm = max(sum(defect[i][j].magnitude()*WEIGHTS[j]/WEIGHTS[i]
                   for j in range(3)) for i in range(3))
    return norm, v[9].lo > 0 and v[10].lo > 0


def prove(evaluate):
    root = tuple(I(I.lift(a).lo, I.lift(b).hi) for a, b in DOMAIN)
    widths = [b.hi-b.lo for b in root]
    stack, leaves, visited, worst = [(root, "")], [], 0, Q(0)
    while stack:
        box, path = stack.pop()
        visited += 1
        if visited % 5000 == 0:
            print(f"Cover visited {visited}; leaves {len(leaves)}", flush=True)
        if visited > 200000:
            raise RuntimeError("INCONCLUSIVE: budget exhausted")
        try:
            norm, extras = check(evaluate, box)
        except (ValueError, ZeroDivisionError):
            norm, extras = Q(1000), False
        if norm < CONTRACTION and extras:
            leaves.append({"path": path, "norm_upper": str(norm)})
            worst = max(worst, norm)
        else:
            if len(path) >= 56:
                raise RuntimeError(f"INCONCLUSIVE: depth exhausted {path}: {float(norm)}")
            left, right = split(box, widths)
            stack.extend(((right, path+"1"), (left, path+"0")))
    paths = sorted(leaf["path"] for leaf in leaves)
    assert len(set(paths)) == len(paths)
    assert all(not b.startswith(a) for a, b in zip(paths, paths[1:]))
    assert sum(Q(1, 2**len(p)) for p in paths) == 1
    for leaf in leaves:
        box = root
        for bit in leaf["path"]:
            box = split(box, widths)[int(bit)]
        norm, extras = check(evaluate, box)
        assert extras and norm < CONTRACTION and norm == Q(leaf["norm_upper"])
    return leaves, visited, worst


def main():
    started = time.perf_counter()
    tm = Q(21, 1000)
    q1_bound, q2_bound = 2+30*tm+6*tm/Q(13, 10), 2+15*tm+3*tm/Q(13, 10)
    plate_lower = 1/(Q(1401, 1000)*(1+tm*tm))
    plate_upper = 1/Q(13, 10)+tm*tm/Q(13, 10)**3
    lever_error = tm*(q1_bound+q2_bound)/Q(13, 10)
    assert plate_lower > Q(7, 10) and plate_upper < Q(77, 100)
    assert 2+3*plate_lower-lever_error > 4
    assert 15+3*plate_upper+lever_error < 18
    evaluate, identities = derive()
    print("Upstream symbolic derivation complete", flush=True)
    leaves, visited, worst = prove(evaluate)
    root = tuple(I(I.lift(a).lo, I.lift(b).hi) for a, b in DOMAIN)
    context_jac = evaluate(*root)[12:]
    context_bounds = {}
    for j, name in enumerate(("F3", "T", "q", "d")):
        bound = max(abs(P[i])*I.lift(context_jac[4*i+j]).magnitude()/WEIGHTS[i] for i in range(3))
        rounded = Q(-((-bound.numerator*1000)//bound.denominator), 1000)
        assert rounded >= bound
        context_bounds[name] = str(rounded)
    result = {"status": "PROVED", "domain": [[str(x) for x in b] for b in DOMAIN],
              "weights": list(map(str, WEIGHTS)), "diagonal_preconditioner": list(map(str, P)),
              "declared_contraction": str(CONTRACTION), "contraction_upper": str(worst),
              "contraction_display_only": float(worst), "leaves": len(leaves),
              "visited": visited, "coverage_replayed": True, "identities": identities,
              "ray_lever_strict_lower": "4", "ray_lever_strict_upper": "18",
              "preconditioned_context_derivative_bounds": context_bounds,
              "certificate": leaves, "seconds_display_only": time.perf_counter()-started,
              "scope": "Whole unknown upstream hardware box, fixed recovered last-ray state; not raw samples"}
    path = Path("experiments/results/p3_broad_2026_09_30/upstream_geometry_inverse.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "leaves", "visited",
          "contraction_display_only", "coverage_replayed", "seconds_display_only")}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
