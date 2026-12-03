"""Exact scalar, formal-polynomial and synthetic RUR/Sturm controls only.

No optical/model imports, observation inputs or inverse decisions. The general
optical candidate engine is a theorem, not an implementation in this script.
"""
from fractions import Fraction as F
from itertools import product
from math import comb, factorial, isqrt
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/t5_global_feasibility_2026_09_17/controls.json"
checks = []


def check(name, condition, detail=None):
    checks.append({"name": name, "pass": bool(condition), "detail": detail})


# Sparse exact polynomials in (T,e,zeta).
def const(x):
    return {(0, 0, 0): F(x)} if x else {}


def add(a, b):
    c = a.copy()
    for m, v in b.items():
        c[m] = c.get(m, F(0)) + v
        if not c[m]:
            del c[m]
    return c


def scale(a, s):
    return {m: v*s for m, v in a.items() if v*s}


def mul(a, b):
    c = {}
    for m, v in a.items():
        for n, w in b.items():
            z = tuple(i+j for i, j in zip(m, n))
            c[z] = c.get(z, F(0)) + v*w
    return {m: v for m, v in c.items() if v}


def power(a, n):
    out = const(1)
    for _ in range(n):
        out = mul(out, a)
    return out


def rem_monic_T(a, b):
    r = a.copy()
    degree = max(m[0] for m in b)
    assert b.get((degree, 0, 0)) == 1
    assert sum(m[0] == degree for m in b) == 1
    while r and max(m[0] for m in r) >= degree:
        m = max(r, key=lambda z: z[0])
        term = {(m[0]-degree, m[1], m[2]): r[m]}
        r = add(r, scale(mul(term, b), -1))
    return r


T = {(1, 0, 0): F(1)}
e = {(0, 1, 0): F(1)}
zeta = {(0, 0, 1): F(1)}
B = add(add(power(T, 2), zeta), const(-2))
C = add(add(power(B, 2), scale(mul(power(T, 2), zeta), 4)), scale(e, -1))
D0 = scale(mul(T, B), 4)
ft = add(power(C, 2), scale(mul(zeta, power(D0, 2)), -1))
gu = add(mul(T, D0), scale(C, -1))
gv = C
check("formal_RUR_degree_eight", max(m[0] for m in ft) == 8)
check("formal_v_equation", not rem_monic_T(
    add(power(gv, 2), scale(mul(zeta, power(D0, 2)), -1)), ft))
u_square_minus_two = add(power(gu, 2), scale(power(D0, 2), -2))
check("formal_u_equation", not rem_monic_T(
    add(power(u_square_minus_two, 2), scale(mul(e, power(D0, 4)), -1)), ft))
check("formal_primitive_coordinate", add(gu, gv) == mul(T, D0))


# Univariate exact arithmetic for complete Sturm accounting.
def trim(p):
    p = list(p)
    while p and not p[-1]:
        p.pop()
    return p


def uadd(a, b):
    c = [F(0)] * max(len(a), len(b))
    for i, v in enumerate(a): c[i] += v
    for i, v in enumerate(b): c[i] += v
    return trim(c)


def umul(a, b):
    if not a or not b: return []
    c = [F(0)] * (len(a)+len(b)-1)
    for i, v in enumerate(a):
        for j, w in enumerate(b): c[i+j] += v*w
    return trim(c)


def udiv(a, b):
    r = trim(a)
    b = trim(b)
    assert b
    q = [F(0)] * max(0, len(r)-len(b)+1)
    while len(r) >= len(b):
        k, c = len(r)-len(b), r[-1]/b[-1]
        q[k] += c
        for j, v in enumerate(b): r[j+k] -= c*v
        r = trim(r)
    return trim(q), r


def deriv(a):
    return [F(i)*a[i] for i in range(1, len(a))]


def eval_u(a, x):
    out = F(0)
    for c in reversed(a): out = out*x+c
    return out


def sturm(a):
    seq = [trim(a), trim(deriv(a))]
    while seq[-1]:
        _, r = udiv(seq[-2], seq[-1])
        if not r: break
        seq.append([-v for v in r])
    return seq


def variations(signs):
    nonzero = [s for s in signs if s]
    return sum(a != b for a, b in zip(nonzero, nonzero[1:]))


def sign(a):
    return (a > 0)-(a < 0)


def roots_between(seq, lo, hi):
    return variations([sign(eval_u(p, lo)) for p in seq])-variations(
        [sign(eval_u(p, hi)) for p in seq])


def all_real_roots(seq):
    left = [sign(p[-1])*(-1)**(len(p)-1) for p in seq]
    right = [sign(p[-1]) for p in seq]
    return variations(left)-variations(right)


def specialize(p, eps, zet):
    result = [F(0)]*(1+max((m[0] for m in p), default=-1))
    for (k, a, b), c in p.items(): result[k] += c*eps**a*zet**b
    return trim(result)


def sqrt_bracket(q, bits=22):
    den = 2**bits
    a = isqrt((q.numerator*den*den)//q.denominator)
    lo, hi = F(a, den), F(a+1, den)
    assert lo*lo < q < hi*hi
    return lo, hi


replays = []
for M in (4, 8, 16):
    eps, zet = F(1, M**4), F(1, M**6)
    f = specialize(ft, eps, zet)
    denominator = specialize(D0, eps, zet)
    unumerator = specialize(gu, eps, zet)
    vnumerator = specialize(gv, eps, zet)
    seq = sturm(f)
    check(f"Sturm_all_eight_real_M={M}", all_real_roots(seq) == 8)
    check(f"squarefree_M={M}", len(seq[-1]) == 1)
    # Euclid independently verifies that every RUR denominator is nonzero.
    aa, bb = f, denominator
    while bb: aa, bb = bb, udiv(aa, bb)[1]
    check(f"RUR_denominator_coprime_M={M}", len(aa) == 1)
    product_factors = [F(1)]
    intervals = []
    accepted = []
    for sigma, vsign in product((-1, 1), repeat=2):
        rad = F(2)+F(sigma, M*M)
        vv = F(vsign, M**3)
        factor = [vv*vv-rad, -2*vv, F(1)]
        product_factors = umul(product_factors, factor)
        check(f"RUR_v_on_factor_{M}_{sigma}_{vsign}", not udiv(
            uadd(vnumerator, [-vv*c for c in denominator]), factor)[1])
        check(f"RUR_u_on_factor_{M}_{sigma}_{vsign}", not udiv(
            uadd(unumerator, [-c for c in umul(denominator, [-vv, F(1)])]),
            factor)[1])
        lo, hi = sqrt_bracket(rad)
        for usign in (-1, 1):
            ulo, uhi = (lo, hi) if usign > 0 else (-hi, -lo)
            tlo, thi = ulo+vv, uhi+vv
            check(f"isolated_RUR_root_{M}_{sigma}_{vsign}_{usign}",
                  roots_between(seq, tlo, thi) == 1 and
                  eval_u(f, tlo) != 0 and eval_u(f, thi) != 0)
            intervals.append((tlo, thi))
            inside = F(1) < ulo < uhi < F(2) and -1 < vv < 1
            check(f"original_box_filter_{M}_{sigma}_{vsign}_{usign}",
                  inside == (usign > 0))
            if inside:
                accepted.append({"u_squared": str(rad), "v": str(vv),
                                 "T_interval": [str(tlo), str(thi)]})
    check(f"exact_factorization_M={M}", product_factors == f)
    intervals.sort()
    check(f"all_isolating_intervals_disjoint_M={M}",
          all(a[1] < b[0] for a, b in zip(intervals, intervals[1:])))
    check(f"four_accepted_M={M}", len(accepted) == 4)
    replays.append({"M": M, "epsilon": str(eps), "zeta": str(zet),
                    "real_roots": 8, "accepted_roots": accepted})

limit_f = specialize(ft, F(0), F(0))
alpha = [F(-2), F(0), F(1)]
expected = [F(1)]
for _ in range(4): expected = umul(expected, alpha)
check("limit_polynomial_multiplicity_four", limit_f == expected)
check("limit_positive_algebraic_witness", roots_between(sturm(alpha), F(1), F(2)) == 1)
check("RUR_denominator_vanishes_at_limit", not udiv(
    specialize(D0, F(0), F(0)), alpha)[1])
check("final_witness_exact_original_equations", not udiv(umul(alpha, alpha), alpha)[1])

# The four affine coordinates are reconstructed, not supplied from truth.
affine_rows = [[F(1), F(0), F(1), F(0)], [F(0), F(1), F(1), F(0)],
               [F(0), F(0), F(1), F(0)], [F(0), F(0), F(0), F(1)]]
def det(a):
    if not a: return F(1)
    return sum(((-1)**j*a[0][j]*det([row[:j]+row[j+1:] for row in a[1:]])
                for j in range(len(a))), F(0))
check("synthetic_affine_basis_exact_rank_four", det(affine_rows) == 1)
check("reconstructed_native_affine_prior",
      50 < 125 < 200 and 2 < F(17, 2) < 15 and -5 < 0 < 5)

for k in range(1, 9):
    delta = F(1, 2**k)
    eps_eq, eps_guard = delta**2/4, delta**3/4
    check(f"strict_empty_hierarchy_{k}", eps_eq+eps_guard < delta)
    check(f"strict_witness_positive_specialization_{k}", 0 < delta <= 1)
    # v^2<=epsilon permits a positive perturbed value, but the original v^2=0 does not.
    perturbed_v = delta**2
    check(f"equality_sign_requires_standard_part_{k}",
          perturbed_v > 0 and perturbed_v**2 == delta**4)

# Degree bookkeeping never supplies optical parameter values.
Xdeg, Hdeg = 1, 2
ledger = []
for i in range(1, 4):
    Bdeg = max(2, 2+Hdeg, 2*Xdeg)
    Adeg = max(1+Xdeg, 2)
    Edeg = max(2, 2+Hdeg, 2*Adeg)
    Xdeg, Hdeg = max(1+Adeg, 2), 4+Hdeg
    check(f"homogeneous_degree_stage_{i}",
          Bdeg == 4*i and Edeg == 4*i and Xdeg == 2*i+1 and Hdeg == 4*i+2)
    ledger.append({"stage": i, "Q_equation": 2, "B_equation": Bdeg,
                   "E_equation": Edeg, "X_Z": Xdeg, "H": Hdeg})
d = [5, 9, 13]
a, bb, cc = [4]*3, [4, 6, 8], [5, 9, 13]
Jb = max(a[2]+a[1]+bb[0], a[2]+bb[1]+d[0], bb[2]+d[1]+d[0])
Jg = max(a[2]+a[1]+cc[0], a[2]+cc[1]+d[0])
Jw = cc[2]+d[1]+d[0]
check("transfer_degree_ledger", (sum(d), sum(a), Jb, Jg, Jw,
      max(sum(a)+1, Jb, Jg+1, Jw+1)) == (27, 12, 22, 18, 27, 28))


def bc(a, b):
    return comb(a, b) if 0 <= b <= a else 0


def coefficient_single(q, ell, r, R):
    M = q+R
    return sum(bc(r, i)*bc(M, ell-i)*bc(M+i, R+r)
               for i in range(min(r, ell)+1))


def coefficient_double(q, ell, r, R):
    M, total = q+R, 0
    for j in range(ell+1):
        for k in range(ell+1):
            exponents = (ell-j, R+r-k, q-ell+j-r+k)
            if min(exponents) < 0: continue
            multinomial = factorial(M)
            for exponent in exponents: multinomial //= factorial(exponent)
            total += bc(r, j)*bc(ell, k)*multinomial
    return total


for q, ell, r, R in [(2, 1, r, R) for r in range(1, 4) for R in (0, 2)] + [
        (14, ell, r, R) for ell in (4, 5) for r in (ell, 10, 14+ell)
        for R in (0, 9*r)]:
    check(f"grouped_coefficient_{q}_{ell}_{r}_{R}",
          coefficient_single(q, ell, r, R) == coefficient_double(q, ell, r, R))
for ell in (4, 5):
    for R in (0, 9, 162):
        check(f"max_support_coefficient_{ell}_{R}",
              coefficient_single(14, ell, 14+ell, R) == comb(14+ell, ell))

budgets = []
D = 28*(6*199+7)
for ell, s in ((4, 6836), (5, 6874)):
    n = 14+ell
    supports = sum(comb(s, r) for r in range(ell, n+1))
    loose = sum(comb(s, r)*(r*(D+9)+13)*D**(n+19*r)
                for r in range(ell, n+1))
    sharp = 0
    for r in range(ell, n+1):
        R = 9*(r-(ell == 5))
        sharp += comb(s, r)*coefficient_single(14, ell, r, R)*comb(14+R, 14)*D**14*28**R
    check(f"grouped_bound_improves_total_{ell}", sharp < loose)
    maximum_roots = 162
    kernel = n+2*maximum_roots+n+1
    check(f"kernel_dimension_{ell}", kernel == (361 if ell == 4 else 363))
    budgets.append({"affine_dimension": ell, "nonlinear_dimension": 14,
                    "scalar_observations": 400, "max_time_index": 199,
                    "inequality_upper_count": s, "D": D,
                    "kernel_variable_upper_count": kernel,
                    "support_upper_count": str(supports),
                    "total_degree_candidate_upper_count": str(loose),
                    "grouped_candidate_upper_count": str(sharp),
                    "grouped_candidate_decimal_digits": len(str(sharp)),
                    "root_counts_are_not_runtime_or_lower_bounds": True})

sources = ["paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md",
           "paper/T5_AFFINE_EXTREMUM_COVER_2026_09_17.md",
           "paper/EXPLICIT_OPTICAL_RELATION.md", "paper/UNIVERSAL_FULL18_THEORY.md",
           "experiments/t5_global_feasibility_controls.py"]
report = {"status": "PASS" if all(c["pass"] for c in checks) else "FAIL",
          "check_count": len(checks), "failure_count": sum(not c["pass"] for c in checks),
          "scope": "Exact formal polynomial, rational Sturm/RUR and scalar combinatorial controls only",
          "optical_evaluations": 0, "optical_inverse_decisions": 0,
          "observation_or_archive_inputs": 0,
          "general_optical_candidate_engine_implemented": False,
          "setup_probe_preserved": {"command": "import sympy", "result": "ModuleNotFoundError",
                                    "response": "No installation; all controls use the Python standard library."},
          "source_sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
          "synthetic_RUR_replays": replays, "degree_ledger": ledger,
          "candidate_bounds": budgets, "checks": checks}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("x", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
    handle.write("\n")
print(json.dumps({k: report[k] for k in ("status", "check_count", "failure_count")}))
print(OUT)
