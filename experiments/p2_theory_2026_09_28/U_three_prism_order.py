"""Exact all-box physical-order proof for the R5 three-prism product family.

The third prism is retained as a flat refracting plate wherever it lies.
Uses T's integer interval arithmetic, with no sampled optical systems.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import sympy as sp
from T_scale_invariant_inverse import Interval as I, SCALE


def derive():
    T, h, q, v, w, l, ll, lll = sp.symbols("T h q v w l ll lll", real=True)
    H = 1+T*T
    hp = h*(h+2)*T/((h+1)*H)

    def D(a):
        return sp.factor(sp.diff(a, T)+hp*sp.diff(a, h))

    n2 = ((h+1)**2+T*T)/H
    tau = T/(h+1)
    tp = n2/(h+1)**3
    tpp = -3*n2*(n2-1)*T/(h+1)**5
    tppp = -3*n2*(n2-1)/(h+1)**5+15*n2*(n2-1)**2*T*T/(h+1)**7
    assert sp.factor(D(tau)-tp) == 0
    assert sp.factor(D(tp)-tpp) == 0
    assert sp.factor(D(tpp)-tppp) == 0
    b = H*h
    c = H*T*h*(3*h+2)/2
    e = -T*h/(h+1)
    e2 = -h*(H+T*T/(h+1)**2)
    upstream_second = 2*(e2/b**2-e*c/b**3)
    expected = (-2+T*T*(h+2)*(h-1)/(h+1)**2)/(h*H**2)
    assert sp.factor(upstream_second-expected) == 0

    L1, L2 = v+l, q*e+l*b
    C20, C02 = (w+ll)/2, q*e2+l*c+ll*b*b/2
    C11 = v*e+q*D(e)+ll*b+l*D(b)
    C12 = v*e2+q*D(e2)+ll*c+l*D(c)+lll*b*b/2+ll*b*D(b)
    C21 = (w*e+2*v*D(e)+q*D(D(e))+lll*b+2*ll*D(b)+l*D(D(b)))/2
    W = (L1*C12-L2*C21)*L1*L2-C11*(L1*L1*C02-L2*L2*C20)
    R = sp.factor(W/h**2)
    reflected = {T: -T, q: -q, w: -w, ll: -ll}
    assert sp.factor(R.xreplace(reflected)-R) == 0

    # Independent-coordinate covariance, including quadratic terms.
    a, z, c1, c2, c20, c02, c11, c12, c21 = sp.symbols("a z c1 c2 c20 c02 c11 c12 c21")
    def invariant(x1, x2, x20, x02, x11, x12, x21):
        return (x1*x12-x2*x21)*x1*x2-x11*(x1*x1*x02-x2*x2*x20)
    old = invariant(c1, c2, c20, c02, c11, c12, c21)
    changed = invariant(a*c1, c2, z*c1+a*a*c20, c02, a*c11,
                        a*c12, z*c11+a*a*c21)
    assert sp.expand(changed-a**3*old) == 0
    assert sp.expand(invariant(c2, c1, c02, c20, c11, c21, c12)+old) == 0
    return R, L1, L2, C20, C02, C11, C12, C21


def compile_intervals(expressions):
    replacements, output = sp.cse(expressions, symbols=sp.numbered_symbols("z"))
    expr = [v for _, v in replacements]+output
    assert not any(e.atoms(sp.Float) for e in expr)
    constants = sorted({c for e in expr for c in e.atoms(sp.Rational) if c.q != 1}, key=str)
    symbols = {v: sp.Symbol(f"C{i}") for i, v in enumerate(constants)}
    code = "def evaluate(T,h,q,v,w,l,ll,lll):\n"
    code += "\n".join(" "+str(k)+" = "+sp.pycode(v.xreplace(symbols)) for k, v in replacements)
    code += "\n return ["+", ".join(sp.pycode(v.xreplace(symbols)) for v in output)+"]"
    namespace = {str(symbols[v]): I.lift(Q(int(v.p), int(v.q))) for v in constants}
    exec(code, namespace)
    return namespace["evaluate"]


def bounds(evaluate, box, pair):
    T, f1, f2, f3, r, g, p = box
    fs, H = (f1, f2, f3), 1+T*T
    i, j = pair  # Zero-based physical order positions, i < j.
    f, h = fs[i], fs[j]
    tau = [T/(F+1) for F in fs]
    n2 = [((F+1)**2+T*T)/H for F in fs]
    tp = [n/(F+1)**3 for n, F in zip(n2, fs)]
    tpp = [-3*n*(n-1)*T/(F+1)**5 for n, F in zip(n2, fs)]
    tppp = [-3*n*(n-1)/(F+1)**5+15*n*(n-1)**2*T*T/(F+1)**7 for n, F in zip(n2, fs)]
    q1 = r*(p+(6+i*g)*T+3*sum(tau[:i+1]))
    q = q1+r*(j-i)*g*T+3*r*sum(tau[i+1:j+1])
    v = r*(j-i)*g+3*r*sum(tp[i+1:j+1])-q1*T/((f+1)*H)
    w = q1*(-2+T*T*(f+2)*(f-1)/(f+1)**2)/(f*H**2)+3*r*sum(tpp[i+1:j+1])
    l = 1+3*r*sum(tp[j+1:])
    ll = 3*r*sum(tpp[j+1:])
    lll = 3*r*sum(tppp[j+1:])
    return evaluate(T, h, q, v, w, l, ll, lll)


def main():
    expressions = derive()
    evaluate = compile_intervals(expressions)
    domain = [(0, Q(21, 1000))]+[(Q(3, 10), Q(401, 1000))]*3
    domain += [(Q(1, 215), Q(1, 50)), (2, 15), (-1, 1)]
    box = tuple(I(I.lift(a).lo, I.lift(b).hi) for a, b in domain)
    report = []
    for pair in ((0, 1), (0, 2), (1, 2)):
        R, L1, L2, C20, C02, C11, C12, C21 = bounds(evaluate, box, pair)
        assert Q(R.lo, SCALE) > Q(1, 50)
        assert Q(L1.lo, SCALE) > 1
        assert Q(L2.lo, SCALE) > Q(29, 100)
        T, f = box[0], box[pair[0]+1]
        amax = Q(31, 100)
        a = ((1+T*T)*f*amax).magnitude()
        b = ((1+T*T)*T*f*(3*f+2)*amax**2/2).magnitude()
        native_bounds = [215*L1.magnitude()*a, 215*L2.magnitude()*amax,
            215*(L1.magnitude()*b+C20.magnitude()*a*a),
            215*C02.magnitude()*amax**2, 215*C11.magnitude()*a*amax,
            215*C12.magnitude()*a*amax**2,
            215*(C11.magnitude()*b+C21.magnitude()*a*a)*amax]
        assert max(native_bounds) < 50
        report.append({"pair": [i+1 for i in pair],
                       "intervals": [[str(Q(a.lo, SCALE)), str(Q(a.hi, SCALE))] for a in (R, L1, L2)],
                       "R_lower_display_only": float(Q(R.lo, SCALE)),
                       "native_jet_bounds": list(map(str, native_bounds)),
                       "max_native_jet_display_only": float(max(native_bounds))})
    coefficient = 50**6*Q(3, 10)**4*Q(3, 10)**2*Q(1, 50)*Q(29, 100)
    assert coefficient > 65000
    # Direct derivative bounds above, not a large Cauchy majorant.
    jet_bound = 50
    jet_allowance = Q(65000, 48*jet_bound**5)  # Multiply by a0^8.
    result = {"status": "PROVED", "domain": [[str(v) for v in ab] for ab in domain],
              "interval_scale": SCALE, "cases": report, "boxes_per_case": 1,
              "declared_R_lower": "1/50", "declared_S_lower_over_a0_power8": 65000,
              "derived_S_lower_over_a0_power8": str(coefficient),
              "coefficient_bound": jet_bound, "jet_error_allowance_over_a0_power8": str(jet_allowance),
              "scope": "R5 physical order from labelled normalized response jets; not raw scan data or Lean"}
    path = Path("experiments/results/p3_broad_2026_09_29/three_prism_order.json")
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "cases": [
        {k: row[k] for k in ("pair", "R_lower_display_only", "max_native_jet_display_only")}
        for row in report], "coefficient_bound": jet_bound}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
