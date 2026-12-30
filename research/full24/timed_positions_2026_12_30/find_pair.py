"""Two different setups of m prisms that cannot be told apart by 3m + 3 timed positions.

taylor     the spots agree to order 3m + 2 at time zero. This pair serves every choice of times
           (Section 5 of the note timed_positions.md)
exposures  the spots agree at the exposures 0, 1, ..., 3m + 2 at ordinary rates. An example
The search: the determinant of the derivative of these 6m + 6 numbers has one sign at the reference
setup and the other at some setups near it. Between the two it is zero, and the map from
setups to the 6m + 6 numbers folds there. Two setups on the two sides of the fold have the same image.
The script finds the zero by bisection, steps to one side, rounds that setup to four decimals and
solves for its partner by Newton steps at 240 bits. certify.py proves that the partner exists.

    python -B find_pair.py taylor|exposures 2|3        writes taylor2.json and so on
"""
import json
import sys
from pathlib import Path

import gmpy2
import numpy as np

import jets
from setups import TURNS, reference

HERE = Path(__file__).resolve().parent
gmpy2.get_context().precision = 240
mpfr = gmpy2.mpfr
SEED = 1
STEP = {2: 0.5, 3: 0.4}                                  # how far from the fold, in the sizes below
EXPOSURES = False


def positive(v, name):
    if not v > 0:
        raise ValueError(name)


NUM = jets.Numbers(object, gmpy2.sqrt, gmpy2.cos, gmpy2.sin, positive)


def sizes(m):
    """Typical size of a change of each unknown."""
    return np.array([1.0] * m + [0.05] * (4 * m) + [0.05] * m + [20, 2, 0.02, 0.02, 0.5, 0.5])


def table(x, m):
    values, rows = jets.table([mpfr(v) for v in x], m, NUM, EXPOSURES)
    return np.array(values, dtype=object), np.array(rows, dtype=object)


def factor(A):
    A, n, order, sign = A.copy(), len(A), list(range(len(A))), 1
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(A[i, k]))
        if p != k:
            A[[k, p]] = A[[p, k]]
            order[k], order[p], sign = order[p], order[k], -sign
        A[k + 1:, k] = A[k + 1:, k] / A[k, k]
        A[k + 1:, k + 1:] = A[k + 1:, k + 1:] - np.outer(A[k + 1:, k], A[k, k + 1:])
        sign = sign if A[k, k] > 0 else -sign
    return A, order, sign


def solve(f, b):
    A, order, _ = f
    y = np.array([b[i] for i in order], dtype=object)
    for i in range(1, len(y)):
        y[i] = y[i] - (A[i, :i] * y[:i]).sum()
    for i in range(len(y) - 1, -1, -1):
        rest = (A[i, i + 1:] * y[i + 1:]).sum() if i < len(y) - 1 else 0
        y[i] = (y[i] - rest) / A[i, i]
    return y


def sign(x, m):
    return factor(table(x, m)[1] * SCALE)[2]


def newton(x, target, m):
    for _ in range(40):
        values, J = table(x, m)
        step = solve(factor(J * SCALE), values - target)
        big = max(abs(float(s)) for s in step)
        x = x - SCALE * step * mpfr(1 if big < 0.3 else 0.3 / big)
        if big < 1e-60:
            return x
    raise SystemExit("no convergence")


def main(kind, m):
    global SCALE, EXPOSURES
    EXPOSURES = kind == "exposures"
    SCALE = np.array([mpfr(float(s)) for s in sizes(m)], dtype=object)
    x0 = np.array([float(q) for q in reference(m, TURNS)])
    x0[:m] *= 2 * np.pi if EXPOSURES else 20             # radians per exposure, or 1.3, -1.9, 0.7
    first, rng = sign(x0, m), np.random.default_rng(SEED)
    for trial in range(200):
        x1 = x0 + rng.normal(0, 0.5, len(x0)) * sizes(m) * np.r_[[0.25] * m, np.ones(len(x0) - m)]
        try:
            if sign(x1, m) != first:
                break
        except ValueError:
            continue
    print(f"{kind}, {m} prisms: random setup {trial} has the other sign of the determinant")
    a, b = [np.array([mpfr(float(v)) for v in x], dtype=object) for x in (x0, x1)]
    low, high = mpfr(0), mpfr(1)
    for _ in range(70):
        middle = (low + high) / 2
        low, high = (middle, high) if sign(a + (b - a) * middle, m) == first else (low, middle)
    fold = a + (b - a) * (low + high) / 2
    J = table(fold, m)[1] * SCALE
    f, ft = factor(J), factor(J.T)
    k = np.array([mpfr(1)] * len(x0), dtype=object)
    for _ in range(4):                                    # null vector by inverse iteration
        k = solve(ft, k)
        k = solve(f, k / max(abs(e) for e in k))
        k = k / gmpy2.sqrt((k * k).sum())
    k = k * SCALE
    print("  setup on the fold:   ", " ".join("%.4f" % float(v) for v in fold))
    print("  direction, in sizes: ", " ".join("%.3f" % float(v / s) for v, s in zip(k, SCALE)))
    A = ["%.4f" % float(v) for v in fold + k * mpfr(STEP[m])]
    exact = np.array([mpfr(t) for t in A], dtype=object)
    target = table(exact, m)[0]
    start, other = mpfr("0.01"), None
    while True:                                           # follow the partner from the fold outward
        t = min(start, mpfr(STEP[m]))
        goal = target if t == STEP[m] else table(fold + k * t, m)[0]
        guess = fold - k * t if other is None else fold + (other - fold) * (t / last)
        other, last = newton(guess, goal, m), t
        if t == STEP[m]:
            break
        start = start * 2
    B = ["{0:.70f}".format(v) for v in other]
    print("  first setup:         ", " ".join(A))
    print("  second setup:        ", " ".join("%.4f" % float(v) for v in B))
    (HERE / f"{kind}{m}.json").write_text(json.dumps(dict(kind=kind, prisms=m, first=A, second=B), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
