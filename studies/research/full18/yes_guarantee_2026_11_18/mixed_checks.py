"""Reproducible checks of mixed closed-band replay on the original full prior."""

from copy import deepcopy
from fractions import Fraction as Q
from unittest.mock import patch

import mixed_replay as mixed
import obstruction


def stock_graph_controls():
    import stock
    from optical_graph import Build, Expr
    # The triple motor endpoint is tan(pi/10), the smaller positive root
    # of 1-10*v^2+5*v^4. Independently populate the emitted local gate
    # graph at this exact endpoint. Check loss of inclusion if it is shifted.
    from decision_backend import _decode, _evaluate, _holds
    cap = _decode({"polynomial_low_to_high": ["1", "0", "-10", "0", "5"],
                   "real_root_index_1_based": 3})
    gate = Build()
    stock._cap(gate, "motor", Q(1,20))
    def gates_at(value):
        w = {"motor": value,
             "motor_cayley_re": (1-value*value)/(1+value*value),
             "motor_cayley_im": 2*value/(1+value*value)}
        re, im = Q(1), Q(0)
        for i, digit in enumerate(bin(10)[2:]):
            re, im = re*re-im*im, 2*re*im
            w[f"motor_square_{i}_re"], w[f"motor_square_{i}_im"] = re, im
            if digit == "1":
                c, s = w["motor_cayley_re"], w["motor_cayley_im"]
                re, im = re*c-im*s, re*s+im*c
                w[f"motor_times_{i}_re"], w[f"motor_times_{i}_im"] = re, im
        return all(_holds(op, _evaluate(poly,w,{})) for op,poly in gate.atoms)
    assert gates_at(cap) and not gates_at(Q(1,3))
    # All sampled clear-face comparisons are closed. Use an exactly rational
    # ray on the last exit face at R, then perturb it on either side. This
    # isolates the aperture arithmetic from stock chart admission.
    qx, tx, g = Q(5,13), Q(5,12), Q(4)
    n, h = (3+qx*qx/3)/2, (3-qx*qx/3)/2
    assert n*n == h*h+qx*qx
    chart = obstruction.scanner(0)
    chart.update(tx=tx, g=g, bx=stock.RADIUS-(6+2*g)*tx-9*qx/h)
    for j in (1, 2, 3):
        chart.update({f"n{j}": n, f"r{j}": 0})
    for shift, expected in ((Q(0),True), (-Q(1,2**120),True), (Q(1,2**120),False)):
        candidate = chart | {"bx": chart["bx"]+shift}
        assert stock._exact_row(Q(0),(0,0),Q(1000),
                                {k:str(v) for k,v in candidate.items()}) == expected
    g = stock.stock_graph([0,0,1], [(0,0)]*3, 1000, "pair")
    assert sum(k.endswith("_aperture") for k in g.labels) == 12
    # This pair scanner attains the non-dyadic output contact while the
    # tracer has already proved a positive clearance margin at every face.
    # Stock verification binds even fields that would be safe under a looser tolerance.
    times, pairs, eps, native, _ = obstruction.family(center=Q(3,10), contact=True)
    result = stock.stock_result(times, pairs, eps, native, "pair")
    assert stock.verify(times, pairs, eps, "pair", result)
    assert not stock.verify(times, pairs, eps, "triple", result)
    tampered = deepcopy(result)
    tampered["certificate"]["bits"] = 16
    assert not stock.verify(times, pairs, eps, "pair", tampered)


def rational_deflection():
    # Prescribe a rational unit direction after the last tilted interface.
    # At normal incidence, tangential Snell gives sin(theta)=r*(n-cos(theta)).
    scanner = obstruction.scanner()
    half_tangent, n = Q(1, 60), Q(3, 2)
    s = 2*half_tangent/(1+half_tangent**2)
    c = (1-half_tangent**2)/(1+half_tangent**2)
    scanner.update(by=0, r1=0, r2=0, r3=s/(n-c), n3=n, v3=0)
    return scanner, Q(scanner["d"])*s/c


def check():
    for contact, distinct in ((True,False), (False,False), (False,True)):
        center = Q(3, 10) if contact else Q(1, 3)
        times, pairs, eps, native, _ = obstruction.family(
            256, center=center, contact=contact, distinct=distinct)
        with patch.object(mixed, "ray_values", side_effect=AssertionError("unneeded algebraic lift")):
            result = mixed.mixed_result(times, pairs, eps, native)
        assert result["status"] == "YES" and not result["certificate"]["algebraic_rows"]
        assert bool(result["certificate"]["refined_rows"]) == distinct
        assert result == mixed.mixed_result(times, pairs, eps, result["certificate"]["chart"])
        altered = list(pairs)
        altered[1] = (altered[1][0], altered[1][1] + Q(1, 10))
        assert mixed.mixed_result(times, altered, eps, native) is None
    scanner, x = rational_deflection()
    assert x.denominator & (x.denominator-1)
    eps = Q(1, 100)
    near = Q(1, 2**240)
    # Include an enormous local clock denominator on a parallel rotating
    # plate. These slots do not enter the ray and must not trigger root
    # isolation. The whole rational exact lift is inexpensive in this case.
    times = [1/Q(2**97-1), 0, 0, 0]
    pairs = [(x, 0), (x-eps, 0), (x+eps, 0), (x, 0)]
    result = mixed.mixed_result(times, pairs, eps, scanner)
    assert result["status"] == "YES" and result["certificate"]["algebraic_rows"] == [1]
    assert Q(result["certified_slack"]) == 0
    assert mixed.mixed_result(times, pairs, eps, scanner, exact_fallback=False) is None
    assert mixed.mixed_result([times[0]], [(x,0)], 0, scanner)["certificate"]["algebraic_rows"] == [0]
    for offset in [near, -near]:
        assert mixed.mixed_result([0], [(x+offset,0)], 0, scanner) is None
    for key, value in (("d",49), ("v1",1), ("p2",1), ("r1",1), ("ty",1), ("n1",1)):
        assert mixed.mixed_result([], [], 0, scanner | {key: value}) is None
    # Independent replay binds row selectors and precise rational scalars.
    observed = mixed.public.header(*mixed.public.normalize(times, pairs, eps)) | result
    if mixed.public.verify_result(times, pairs, eps, observed):
        for edit in ("switch-row", "source", "epsilon"):
            changed = deepcopy(observed)
            if edit == "switch-row":
                changed["certificate"]["algebraic_rows"] = [0]
            elif edit == "source":
                changed["certificate"]["chart"]["by"] = "1/10"
            else:
                changed["epsilon"] = "1"
            assert not mixed.public.verify_result(times, pairs, eps, changed)
    print("Mixed replay passed stock contacts, sub-grid distinct times, exact roots, "
          "closed-prior rejection, and a changed observation.")


if __name__ == "__main__":
    check()
    stock_graph_controls()
    print("Stock cap encoding, closed sampled aperture, and replay controls passed.")
