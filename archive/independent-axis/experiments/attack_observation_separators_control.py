"""Exact scalar/algebra controls; deliberately no optical imports/evaluations."""
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations, product
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "experiments/results/attack_observation_2026_09_17/separators_control.json"
G, A, LG, LA, PI_UP = F(12, 23), F(3, 4), F(9, 8), F(125, 64), F(22, 7)
checks, failures = {}, []


def check(group, label, condition, detail=None):
    checks[group] = checks.get(group, 0) + 1
    if not condition:
        failures.append(dict(group=group, label=label, detail=detail))


def response(caps, bcap=F(1, 2), indices=(F(181, 100),) * 3):
    """Symbolic coefficients of the nonnegative error recurrence, not rays."""
    pcap = 5 + 6*bcap
    e, d, stages = [F(0)]*3, [F(0)]*3, []
    for i, h in enumerate((15, 15, 200)):
        r = caps[i]
        exit_cap = (pcap + 3*G)/(1-r*G)
        alpha = (1+r*G)/(1-r*A)
        beta = (indices[i]-F(4, 5))/(1-r*A)
        en = [alpha*v for v in e]
        en[i] += beta
        j = [(d[k]+(3+r*exit_cap)*LG*e[k]+(G*exit_cap if k == i else 0))/(1-r*G)
             for k in range(3)]
        dn = [(1+r*A)*j[k]+(h+r*exit_cap)*LA*en[k]+(A*exit_cap if k == i else 0)
              for k in range(3)]
        stages.append(dict(prism=i+1, entry_cap=pcap, exit_cap=exit_cap,
                           alpha=alpha, beta=beta, angular_coefficients=en,
                           position_coefficients=dn))
        pcap = (1+r*A)*exit_cap+h*A
        e, d = en, dn
    return dict(weights=d, stages=stages)


def direct_error(caps, slopes, bcap, indices):
    """Scalar evaluation of the proved linear error recursion only."""
    p, e, d = 5+6*bcap, F(0), F(0)
    for r, v, n, h in zip(caps, slopes, indices, (15, 15, 200)):
        exit_cap = (p+3*G)/(1-r*G)
        en = ((1+r*G)*e+(n-F(4, 5))*v)/(1-r*A)
        j = (d+(3+r*exit_cap)*LG*e+G*exit_cap*v)/(1-r*G)
        d = (1+r*A)*j+(h+r*exit_cap)*LA*en+A*exit_cap*v
        p, e = (1+r*A)*exit_cap+h*A, en
    return d


def knapsack(coefficients, caps, budget):
    left, value = F(budget), F(0)
    allocation = [F(0)]*3
    for i in sorted(range(3), key=lambda k: coefficients[k], reverse=True):
        amount = min(left, caps[i])
        allocation[i] = amount
        value += coefficients[i]*amount
        left -= amount
    return value, allocation


def vertex_max(coefficients, caps, budget):
    """Independent exact enumeration of all 3D box/simplex vertices."""
    vertices = []
    for v in product(*[(F(0), c) for c in caps]):
        if sum(v) <= budget:
            vertices.append(v)
    for free in range(3):
        fixed = [i for i in range(3) if i != free]
        for choices in product(*[(F(0), caps[i]) for i in fixed]):
            v = [F(0)]*3
            for i, q in zip(fixed, choices):
                v[i] = q
            v[free] = budget-sum(choices)
            if 0 <= v[free] <= caps[free]:
                vertices.append(tuple(v))
    return max(sum(c*x for c, x in zip(coefficients, v)) for v in vertices)


def polynomial_controls():
    # Sparse formal polynomials; all indeterminates are abstract scalars.
    nvars = 10
    def const(q): return {(0,)*nvars: F(q)} if q else {}
    def variable(k):
        e = [0]*nvars
        e[k] = 1
        return {tuple(e): F(1)}
    def add(*terms):
        out = {}
        for term in terms:
            for monomial, coefficient in term.items():
                out[monomial] = out.get(monomial, F(0))+coefficient
        return {m: c for m, c in out.items() if c}
    def neg(term): return {m: -c for m, c in term.items()}
    def sub(a, b): return add(a, neg(b))
    def mul(a, b):
        out = {}
        for m, c in a.items():
            for n, d in b.items():
                e = tuple(x+y for x, y in zip(m, n))
                out[e] = out.get(e, F(0))+c*d
        return {m: c for m, c in out.items() if c}
    one = const(1)
    p, pp, g, gp, m, mp, e, ep, t, tp = [variable(k) for k in range(nvars)]
    mg, mpgp = mul(m, g), mul(mp, gp)
    # Algebra after multiplying each actual exit equation by its denominator.
    lhs = mul(sub(one, mg), sub(e, ep))
    rhs = add(sub(mul(sub(one, mg), e), mul(sub(one, mpgp), ep)),
              mul(sub(mg, mpgp), ep))
    check("formal_polynomial", "exit subtraction", lhs == rhs)
    check("formal_polynomial", "product difference",
          sub(mg, mpgp) == add(mul(m, sub(g, gp)), mul(sub(m, mp), gp)))
    h = p  # independent formal distance indeterminate
    lhs = sub(add(mul(sub(one, mul(m, t)), e), mul(h, t)),
              add(mul(sub(one, mul(mp, tp)), ep), mul(h, tp)))
    rhs = add(mul(sub(one, mul(m, t)), sub(e, ep)),
              mul(sub(h, mul(m, ep)), sub(t, tp)),
              neg(mul(mul(sub(m, mp), tp), ep)))
    check("formal_polynomial", "next-flat subtraction", lhs == rhs)


def main():
    if DEST.exists():
        raise FileExistsError(f"Preserving existing evidence: {DEST}")
    polynomial_controls()
    scalar_conditions = {
        "full beam momentum": F(1, 5) < F(9, 20)**2,
        "full beam total wedge budget": F(9, 20)+F(181, 100)*F(2, 25) < F(3, 5),
        "small beam total wedge budget": F(1, 10)+F(181, 100)*F(27, 100) < F(3, 5),
        "positive forward vertical": F(4, 5)-F(1, 3)*F(3, 5) > 0,
        "positive intersection": 1-F(1, 3)*G > 0,
        "positive implicit angular denominator": 1-F(1, 3)*A > 0,
        "glass root lower": F(133, 100) > F(23, 20)**2,
        "glass slope cap": F(3, 5)/F(23, 20) == G,
        "glass slope derivative square": F(100)*F(169)**2/F(133)**3 < LG**2,
        "air slope derivative": F(1)/F(4, 5)**3 == LA,
        "rotor derivative monotonicity": 1-2*F(1, 3)**2 == F(7, 9),
        "tan18 below third": (PI_UP/10)/(1-(PI_UP/10)**2/2) < F(1, 3),
        "tan5 below tenth": (PI_UP/36)/(1-(PI_UP/36)**2/2) < F(1, 10),
    }
    for label, condition in scalar_conditions.items():
        check("scalar_margin", label, condition)

    rng = random.Random(170926031)
    for k in range(100):
        caps = [F(rng.randrange(0, 250), 10000) for _ in range(3)]
        bcap = F(rng.randrange(1, 501), 1000)
        indices = [F(rng.randrange(130, 182), 100) for _ in range(3)]
        slopes = [F(rng.randrange(0, 1001), 1000) for _ in range(3)]
        response_value = response(caps, bcap, indices)
        lhs = direct_error(caps, slopes, bcap, indices)
        rhs = sum(w*v for w, v in zip(response_value["weights"], slopes))
        check("synthetic_linear_recurrence", str(k), lhs == rhs,
              dict(caps=caps, bcap=bcap, indices=indices, slopes=slopes))

    for k in range(100):
        coefficients = [F(rng.randrange(0, 100), rng.randrange(1, 11)) for _ in range(3)]
        caps = [F(rng.randrange(0, 100), 100) for _ in range(3)]
        budget = F(rng.randrange(0, 250), 100)
        value, allocation = knapsack(coefficients, caps, budget)
        reference = vertex_max(coefficients, caps, budget)
        check("synthetic_exact_lp", str(k), value == reference,
              dict(coefficients=coefficients, caps=caps, budget=budget,
                   allocation=allocation, result=value, reference=reference))

    budgets = {}
    declarations = [
        ("full_beam_simplex", [F(2, 25)]*3, F(1, 2), F(2, 25)),
        ("full_beam_equal", [F(2, 75)]*3, F(1, 2), F(2, 25)),
        ("beam_tenth_equal", [F(9, 100)]*3, F(1, 10), F(27, 100)),
        ("beam_tenth_simplex", [F(27, 100)]*3, F(1, 10), F(27, 100)),
    ]
    for name, caps, bcap, budget in declarations:
        r = response(caps, bcap)
        weights = r["weights"]
        bound, allocation = knapsack([2*w*PI_UP/F(1000) for w in weights], caps, budget)
        check("reported_budget", name, bound == vertex_max([2*w*PI_UP/F(1000) for w in weights], caps, budget))
        budgets[name] = dict(caps=caps, bcap=bcap, wedge_budget=budget,
                             response=r, return_distance=F(1, 1000),
                             return_bound=bound, maximizing_allocation=allocation)
    check("reported_threshold", "full simplex .001 return",
          budgets["full_beam_simplex"]["return_bound"] < F(322212, 1000000))
    check("reported_threshold", "full equal .001 return",
          budgets["full_beam_equal"]["return_bound"] < F(244886, 1000000))
    check("reported_threshold", "small beam equal .001 return",
          budgets["beam_tenth_equal"]["return_bound"] < F(964491, 1000000))
    max_weight = max(budgets["full_beam_simplex"]["response"]["weights"])
    speed_slope = 2*F(2, 25)*max_weight*PI_UP/F(20)
    check("reported_threshold", "short lag speed coefficient", speed_slope < F(16110575, 1000000))
    check("reported_threshold", "symbolic increment one speed cutoff", speed_slope*F(62, 1000) < 1)

    sources = [Path(__file__).relative_to(ROOT),
               Path("paper/ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md"),
               Path("paper/SCAN_EXCURSION_BOUND.md"),
               Path("paper/RAY_TRANSFER_ELIMINATION.md"),
               Path("paper/ATTACK_EXACT_AMBIGUITY_2026_09_17.md"),
               Path("risley_lattice/fmodel.py")]
    result = dict(scope="Exact scalar/algebra controls only; no optical imports, evaluations, observations or archive inputs.",
                  source_sha256={str(p).replace("\\", "/"): hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
                  check_counts=checks, total_checks=sum(checks.values()), failures=failures,
                  seed=170926031, budgets=budgets, short_lag_speed_coefficient=speed_slope,
                  no_new_recovery_or_classification=True)
    def encode(value):
        if isinstance(value, F):
            return dict(numerator=value.numerator, denominator=value.denominator,
                        approximate=float(value))
        raise TypeError(type(value).__name__)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, default=encode, indent=2)
        stream.write("\n")
    print(json.dumps(dict(report=str(DEST), checks=checks, total_checks=sum(checks.values()),
                          failures=len(failures), passed=not failures)))
    if failures:
        raise AssertionError(f"{len(failures)} failures preserved in {DEST}")


if __name__ == "__main__":
    main()
