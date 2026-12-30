"""Exact synthetic linear-algebra controls, no optical/model/archive imports."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/results/regular_coupled_2026_09_17/controls.json"
COUNTS, FAILURES = {}, []


def check(group, name, condition, detail=None):
    COUNTS[group] = COUNTS.get(group, 0)+1
    if not condition:
        FAILURES.append(dict(group=group, name=name, detail=detail))


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), F(0))


def determinant(matrix):
    a = [[F(x) for x in row] for row in matrix]
    value = F(1)
    for j in range(len(a)):
        pivot = next((i for i in range(j, len(a)) if a[i][j]), None)
        if pivot is None:
            return F(0)
        if pivot != j:
            a[j], a[pivot] = a[pivot], a[j]
            value = -value
        diag = a[j][j]
        value *= diag
        for i in range(j+1, len(a)):
            ratio = a[i][j]/diag
            for k in range(j+1, len(a)):
                a[i][k] -= ratio*a[j][k]
    return value


def solve(matrix, rhs):
    a = [[F(x) for x in row]+[F(b)] for row, b in zip(matrix, rhs)]
    for j in range(len(a)):
        pivot = next((i for i in range(j, len(a)) if a[i][j]), None)
        if pivot is None:
            return None
        a[j], a[pivot] = a[pivot], a[j]
        diag = a[j][j]
        a[j] = [x/diag for x in a[j]]
        for i in range(len(a)):
            if i != j:
                ratio = a[i][j]
                a[i] = [x-ratio*y for x, y in zip(a[i], a[j])]
    return [row[-1] for row in a]


def cofactors(rows):
    return [(-1)**i*determinant(rows[:i]+rows[i+1:]) for i in range(5)]


def circuit_feasible(rows, centers, radii):
    visited = 0
    for subset in combinations(range(len(rows)), 5):
        v = cofactors([rows[i] for i in subset])
        visited += 1
        if abs(dot(v, [centers[i] for i in subset])) > dot([abs(x) for x in v], [radii[i] for i in subset]):
            return False, visited, list(subset)
    return True, visited, None


def vertex_feasible(rows, centers, radii):
    """Independent vertex enumeration of the bounded four-dimensional bands."""
    attempts = 0
    for subset in combinations(range(len(rows)), 4):
        matrix = [rows[i] for i in subset]
        if determinant(matrix) == 0:
            continue
        endpoints = [tuple({centers[i]-radii[i], centers[i]+radii[i]}) for i in subset]
        for rhs in product(*endpoints):
            attempts += 1
            candidate = solve(matrix, rhs)
            if all(abs(dot(row, candidate)-b) <= e for row, b, e in zip(rows, centers, radii)):
                return True, attempts, candidate
    return False, attempts, None


def identity_rows():
    return [[F(i == j) for j in range(4)] for i in range(4)]


class Poly:
    N = 20
    def __init__(self, x=0):
        self.t = x if isinstance(x, dict) else {(0,)*self.N: F(x)}
        self.t = {k: v for k, v in self.t.items() if v}
    @classmethod
    def var(cls, k):
        e = [0]*cls.N
        e[k] = 1
        return cls({tuple(e): F(1)})
    def __add__(self, other):
        other = other if isinstance(other, Poly) else Poly(other)
        terms = dict(self.t)
        for k, v in other.t.items():
            terms[k] = terms.get(k, F(0))+v
        return Poly(terms)
    __radd__ = __add__
    def __neg__(self):
        return Poly({k: -v for k, v in self.t.items()})
    def __sub__(self, other):
        return self+(-other if isinstance(other, Poly) else -Poly(other))
    def __rsub__(self, other):
        return Poly(other)+(-self)
    def __mul__(self, other):
        other = other if isinstance(other, Poly) else Poly(other)
        terms = {}
        for k, v in self.t.items():
            for l, w in other.t.items():
                m = tuple(a+b for a, b in zip(k, l))
                terms[m] = terms.get(m, F(0))+v*w
        return Poly(terms)
    __rmul__ = __mul__


def poly_det(rows):
    total = Poly(0)
    for perm in permutations(range(len(rows))):
        term = Poly((-1)**sum(perm[i] > perm[j] for i in range(len(perm)) for j in range(i+1, len(perm))))
        for i, j in enumerate(perm):
            term *= rows[i][j]
        total += term
    return total


def formal_controls():
    # Abstract source-pattern coefficients. No ray or optical parameter values.
    rows = []
    for i in range(5):
        u, v, h = [Poly.var(3*i+j) for j in range(3)]
        rows.append([u, v, h, Poly(0)] if i < 3 else [u, v, Poly(0), h])
    null = [(-1)**i*poly_det(rows[:i]+rows[i+1:]) for i in range(5)]
    for j in range(4):
        check("formal_polynomial", f"cofactor cancellation column {j}", not sum((null[i]*rows[i][j] for i in range(5)), Poly(0)).t)
    center = [Poly.var(15+i) for i in range(5)]
    check("formal_polynomial", "augmented determinant identity",
          not (poly_det([row+[b] for row, b in zip(rows, center)])-sum((v*b for v, b in zip(null, center)), Poly(0))).t)
    four = [rows[i] for i in (0, 1, 3, 4)]
    ux = four[0][2]*four[1][0]-four[1][2]*four[0][0]
    vx = four[0][2]*four[1][1]-four[1][2]*four[0][1]
    uy = four[2][3]*four[3][0]-four[3][3]*four[2][0]
    vy = four[2][3]*four[3][1]-four[3][3]*four[2][1]
    check("formal_polynomial", "two-axis determinant factorization", not (poly_det(four)+ux*vy-uy*vx).t)
    q = Poly.var(0)
    a = [[1, 0, 1, 0], [q, 1, 1, 0], [0, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0, 1]]
    v = [-q, Poly(1), q-1, Poly(-1), Poly(1)]
    for j in range(4):
        check("formal_polynomial", f"synthetic moving dual column {j}", not sum((v[i]*a[i][j] for i in range(5)), Poly(0)).t)
    b = [Poly(125), 1+125*q+F(17, 2), Poly(0), Poly(F(17, 2)), Poly(0)]
    check("formal_polynomial", "synthetic moving dual unit surplus", not (sum((x*y for x, y in zip(v, b)), Poly(0))-1).t)


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserving existing evidence")
    formal_controls()
    rng = random.Random(170926114)
    cases, total_circuits, total_vertices = [], 0, 0
    for k in range(50):
        m = 2 if k < 35 else (3 if k < 45 else 5)
        optical = []
        for i in range(m):
            u, v, h = F(rng.randrange(-2, 3)), F(rng.randrange(-2, 3)), F(rng.randrange(1, 4))
            optical.append([u, v, h, F(0)] if i % 2 == 0 else [u, v, F(0), h])
        rows = optical+identity_rows()
        centers = [F(rng.randrange(-6, 7), 2) for _ in range(m)]+[F(0)]*4
        radii = [F(rng.randrange(0, 4), 4) for _ in range(m)]+[F(1)]*4
        circuit, nc, separator = circuit_feasible(rows, centers, radii)
        vertex, nv, witness = vertex_feasible(rows, centers, radii)
        total_circuits += nc
        total_vertices += nv
        record = dict(index=k, observation_rows=optical, centers=centers, radii=radii,
                      circuit_feasible=circuit, vertex_feasible=vertex,
                      circuits_visited=nc, vertices_tested=nv,
                      excluding_subset=separator, compatible_vertex=witness)
        cases.append(record)
        check("synthetic_circuit_vs_vertex", str(k), circuit == vertex, record)

    degeneracies = [
        ([[0, 0, 0, 0]], [1], [0], False),
        ([[0, 0, 0, 0]], [0], [0], True),
        ([[1, 0, 0, 0], [2, 0, 0, 0]], [0, 1], [0, 0], False),
        ([[1, 0, 0, 0], [2, 0, 0, 0]], [F(1, 2), 1], [0, 0], True),
        ([[1, 0, 1, 0]]*5, [0, 0, 0, 0, 1], [0]*5, False),
        ([[1, 0, 1, 0]]*5, [0]*5, [0]*5, True),
    ]
    for k, (raw, b, e, expected) in enumerate(degeneracies):
        rows = [[F(x) for x in row] for row in raw]+identity_rows()
        centers, radii = list(map(F, b))+[F(0)]*4, list(map(F, e))+[F(1)]*4
        c, _, _ = circuit_feasible(rows, centers, radii)
        v, _, _ = vertex_feasible(rows, centers, radii)
        check("rank_degenerate_and_equality", str(k), c == v == expected)

    # All four native coordinate error bands and exact extremal noise signs.
    for k in range(10):
        while True:
            matrix = [[F(rng.randrange(-3, 4)) for _ in range(4)] for _ in range(4)]
            det = determinant(matrix)
            if det:
                break
        ell = [F(125), F(17, 2), F(0), F(0)]
        radii = [F(rng.randrange(0, 5), 8) for _ in range(4)]
        for j in range(4):
            cofactor = [(-1)**(i+j)*determinant([[matrix[r][c] for c in range(4) if c != j] for r in range(4) if r != i]) for i in range(4)]
            error = [radius*(1 if c >= 0 else -1) for radius, c in zip(radii, cofactor)]
            centers = [dot(row, ell)-err for row, err in zip(matrix, error)]
            replaced = [[centers[i] if col == j else matrix[i][col] for col in range(4)] for i in range(4)]
            numerator = determinant(replaced)
            budget = dot(radii, [abs(c) for c in cofactor])
            check("native_cramer_noise", f"{k}:{j}", abs(det*ell[j]-numerator) == budget)

    # Synthetic row values only: this function is not an optical forward map.
    def abstract_rows(q, ell):
        d, gap, px, py = ell
        z1, z2 = d-125, gap-F(17, 2)
        return [z1+px, q*z1+z2+px, px, z2+py, py]
    target = [F(0), F(1), F(0), F(0), F(0)]
    endpoint1 = abstract_rows(F(1), [F(126), F(17, 2), F(0), F(0)])
    endpoint2 = abstract_rows(F(-1), [F(124), F(17, 2), F(0), F(0)])
    check("synthetic_global_barrier", "target in attainable convex hull", [(a+b)/2 for a, b in zip(endpoint1, endpoint2)] == target)
    optimizer = [F(125)-F(1, 3), F(17, 2)+F(1, 3), F(1, 6), -F(1, 6)]
    output = abstract_rows(F(-1), optimizer)
    check("synthetic_global_barrier", "sharp global residual witness", max(abs(a-b) for a, b in zip(output, target)) == F(1, 6))
    check("synthetic_global_barrier", "native prior witness", all(lo <= x <= hi for x, lo, hi in zip(optimizer, (50, 2, -5, -5), (200, 15, 5, 5))))
    check("synthetic_global_barrier", "moving noise surplus", 1-6*F(1, 8) == F(1, 4) > 0)
    # On [-1,0] norm is4-2q; on[0,1] it is4; endpoint maxima suffice.
    check("synthetic_global_barrier", "exact uniform cofactor norm", max(4-2*F(-1), 4-2*F(0), F(4)) == 6)
    check("synthetic_global_barrier", "fixed observation pivot well conditioned", abs(determinant([[1, 0, 1, 0], [0, 0, 1, 0], [0, 1, 0, 1], [0, 0, 0, 1]])) == 1)

    paths = [Path(__file__).relative_to(ROOT), Path("paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md"),
             Path("paper/RAY_TRANSFER_ELIMINATION.md"), Path("paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md"),
             Path("paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md"), Path("paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md")]
    result = dict(passed=not FAILURES, scope="Exact formal polynomial and synthetic affine algebra; no optical imports/evaluations, inverse decisions, observation fixtures or archived data.",
                  source_sha256={p.as_posix(): hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                  primary_source="https://sites.math.washington.edu/~rtr/papers/rtr020-ElemVectors.pdf",
                  check_counts=COUNTS, total_checks=sum(COUNTS.values()), failures=FAILURES,
                  synthetic_cases=cases, circuit_subsets_examined=total_circuits,
                  independent_vertices_tested=total_vertices, seed=170926114,
                  exact_barrier=dict(target=target, attainable_endpoints=[endpoint1, endpoint2],
                                     sharp_residual=F(1, 6), attaining_parameters=optimizer,
                                     allowance=F(1, 8), uniform_certificate_surplus=F(1, 4)),
                  optical_evaluations=0, optical_inverse_decisions=0, archived_records_read=0)
    def encode(x):
        if isinstance(x, F):
            return dict(numerator=str(x.numerator), denominator=str(x.denominator))
        raise TypeError(type(x).__name__)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, default=encode, indent=2)
        stream.write("\n")
    print(json.dumps(dict(passed=not FAILURES, total_checks=sum(COUNTS.values()),
                          counts=COUNTS, failures=len(FAILURES), report=str(OUTPUT))))
    if FAILURES:
        raise AssertionError("Failures preserved in exclusive evidence")


if __name__ == "__main__":
    main()
