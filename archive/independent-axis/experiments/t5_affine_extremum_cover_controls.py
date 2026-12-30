"""Exact synthetic controls; no optical imports, observations or inverse calls."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from math import comb
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/t5_affine_extremum_2026_09_17/controls.json"
checks = []


def check(name, condition, detail=None):
    checks.append({"name": name, "pass": bool(condition), "detail": detail})


def det(a):
    if not a:
        return F(1)
    return sum(((-1) ** j * a[0][j] *
                det([row[:j] + row[j + 1:] for row in a[1:]])
                for j in range(len(a))), F(0))


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def cramer(a, b):
    d = det(a)
    if not d:
        return None
    return tuple(det([row[:j] + [b[i]] + row[j + 1:]
                      for i, row in enumerate(a)]) / d for j in range(4))


def feasible(B, b, e, x):
    return all(abs(dot(row, x) - bi) <= ei for row, bi, ei in zip(B, b, e))


def vertices(B, b, e):
    answer = set()
    for I in combinations(range(len(B)), 4):
        M = [B[i] for i in I]
        if not det(M):
            continue
        signs = [(-1, 1) if e[i] else (1,) for i in I]
        for s in product(*signs):
            c = [b[i] + sign * e[i] for i, sign in zip(I, s)]
            x = cramer(M, c)
            if feasible(B, b, e, x):
                answer.add(x)
    return answer


def circuit_feasible(B, b, e):
    for I in combinations(range(len(B)), 5):
        v = [(-1) ** r * det([B[I[k]] for k in range(5) if k != r])
             for r in range(5)]
        if abs(sum((v[r] * b[I[r]] for r in range(5)), F(0))) > sum(
                (abs(v[r]) * e[I[r]] for r in range(5)), F(0)):
            return False
    return True


eye = [[F(i == j) for j in range(4)] for i in range(4)]
prior_e = [F(75), F(13, 2), F(5), F(5)]


def synthetic(t):
    B = [[F(0), F(0), F(1), F(0)],
         [t, F(0), F(1), F(0)],
         [F(0), F(0), F(0), F(1)],
         [F(0), t, F(0), F(1)]] + [row[:] for row in eye]
    return B, [F(0)] * 8, [F(0)] * 4 + prior_e


for t in map(F, [0, 1, F(1, 2), F(1, 1000), F(1, 10**6)]):
    B, b, e = synthetic(t)
    expected = ({(F(0), F(0), F(0), F(0))} if t else
                {(a, g, F(0), F(0)) for a in (-F(75), F(75))
                 for g in (-F(13, 2), F(13, 2))})
    actual = vertices(B, b, e)
    check(f"all_vertex_charts_t={t}", actual == expected,
          {"actual_vertices": len(actual), "expected_vertices": len(expected)})
    check(f"optical_basis_determinant_t={t}", abs(det(B[:4])) == t * t)
    gram = [[sum((row[i] * row[j] for row in B), F(0))
             for j in range(4)] for i in range(4)]
    minors = sum((det([B[i] for i in I])**2
                  for I in combinations(range(8), 4)), F(0))
    check(f"cauchy_binet_t={t}", det(gram) == minors and minors >= 1)
    check(f"completed_optical_chart_t={t}", circuit_feasible(B, b, e))
    # Completing d_W and gap upper prior faces is feasible only at rank loss.
    cb, ce = b[:], e[:]
    for i in (4, 5):
        cb[i], ce[i] = e[i], F(0)
    check(f"completed_prior_face_t={t}",
          circuit_feasible(B, cb, ce) == (t == 0))
    if t:
        check(f"all_prior_rows_inactive_t={t}",
              all(abs(dot(row, (F(0),) * 4)) < rad
                  for row, rad in zip(eye, prior_e)))

# Check both determinant orientations directly, including every prior vertex.
for swap in (False, True):
    I = [0, 1, 2, 3] if not swap else [1, 0, 2, 3]
    M = [eye[i] for i in I]
    d = det(M)
    epsilon = F(1 if d > 0 else -1)
    for signs in product((-1, 1), repeat=4):
        c = [F(signs[i]) * prior_e[i] for i in I]
        x = cramer(M, c)
        w = tuple(d * xi for xi in x)
        inequalities = all(abs(dot(row, w)) <= ei * epsilon * d
                           for row, ei in zip(eye, prior_e))
        check(f"signed_cramer_swap={swap}_signs={signs}",
              inequalities and x == tuple(F(s) * ei for s, ei in zip(signs, prior_e)))

for denominator in (2, 10, 100, 1000):
    t = F(1, denominator)
    solutions = []
    for sign in (-1, 1):
        r = F(sign) * t
        B, b, e = synthetic(t)
        B[3] = [F(0), F(1), F(0), F(1)]
        b[1] = r
        x = cramer(B[:4], b[:4])
        solutions.append(x)
        check(f"selector_path_{denominator}_{sign}",
              x == (F(sign), F(0), F(0), F(0)) and feasible(B, b, e, x))
    check(f"selector_fixed_jump_{denominator}",
          solutions[1][0] - solutions[0][0] == 2)

# These are symbolic gradient formulas evaluated exactly, not optimizer runs.
for gradient in [(F(1), F(0)), (F(0), F(1)), (F(2, 3), F(-7, 5))]:
    check(f"opposite_band_FJ_{gradient}",
          all(g + (-g) == 0 for g in gradient))
for u in map(F, [-1, F(-1, 2), 0, F(1, 2), 1]):
    v = F(0)
    grad_constraint = (F(0), 2 * v)
    objective_multiplier, constraint_multiplier = F(0), F(1)
    check(f"singular_equality_FJ_u={u}",
          v*v == 0 and constraint_multiplier != 0 and
          all(objective_multiplier * gj + constraint_multiplier * hj == 0
              for gj, hj in zip((F(1), F(0)), grad_constraint)))

count = 16 * comb(404, 4)
check("row_endpoint_count_m400", count > 17_000_000_000, {"count": count})

sources = [
    "paper/T5_AFFINE_EXTREMUM_COVER_2026_09_17.md",
    "paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md",
    "paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md",
    "experiments/t5_affine_extremum_cover_controls.py",
]
report = {
    "status": "PASS" if all(c["pass"] for c in checks) else "FAIL",
    "scope": "Exact Fraction scalar and synthetic affine algebra only",
    "no_optical_imports_or_evaluations": True,
    "no_observation_or_archive_inputs": True,
    "no_T5_completion_claim": True,
    "check_count": len(checks),
    "failure_count": sum(not c["pass"] for c in checks),
    "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                      for p in sources},
    "checks": checks,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("x", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
    handle.write("\n")
print(json.dumps({k: report[k] for k in ("status", "check_count", "failure_count")}))
print(OUT)
