"""Check that the guaranteed bounds of bounds.py really bound the model, on random boxes.

For each random box in chart coordinates, sample points of the box and compare
    |model(X) - model(centre) - Jacobian(centre) (X - centre)|   with   bounds()["remainder"].
A single violation is a bug. Also reports how loose the bound is.

    python -B test_bounds.py [COUNT]
"""
import sys

import numpy as np

import bounds
import chart


def random_centre(rng):
    g, d = rng.uniform(6, 11), rng.uniform(100, 150)
    ell = np.array(chart.levers(g, d))
    r = rng.uniform(0.06785, 0.06802, 3)
    a = r * ell * np.exp(1j * rng.uniform(-np.pi, np.pi, 3))
    q = rng.uniform(0, 0.0086) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    c = rng.uniform(0, 2.5) * np.exp(1j * rng.uniform(-np.pi, np.pi))
    W = rng.uniform(-125, 125, 3)
    return np.r_[W, a.real, a.imag, c.real, c.imag, q.real, q.imag, g, d]


def sample(rng, X, rad):
    """A random point with the stated radii (complex moduli for a, c, q)."""
    def disk(r):
        return r * np.sqrt(rng.uniform()) * np.exp(1j * rng.uniform(-np.pi, np.pi)) if rng.uniform() < .5 \
            else r * np.exp(1j * rng.uniform(-np.pi, np.pi))
    Y = X.copy()
    Y[0:3] += rad["rw"] * rng.choice([-1, 1, rng.uniform(-1, 1)], 3)
    da = np.array([disk(r) for r in rad["ra"]])
    Y[3:6] += da.real
    Y[6:9] += da.imag
    dc, dq = disk(rad["rc"]), disk(rad["rq"])
    Y[9] += dc.real; Y[10] += dc.imag; Y[11] += dq.real; Y[12] += dq.imag
    Y[13] += rad["rg"] * rng.choice([-1, 1, rng.uniform(-1, 1)])
    Y[14] += rad["rd"] * rng.choice([-1, 1, rng.uniform(-1, 1)])
    return Y


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(17)
    ex = bounds.Expansion()
    tau = np.linspace(-1, 1, 41)
    skipped, violations, ratios = 0, 0, []
    for trial in range(count):
        X = random_centre(rng)
        scale = 10 ** rng.uniform(-3, 0)
        rad = dict(rw=scale * rng.uniform(0, 0.3, 3), ra=scale * rng.uniform(0, 0.3, 3), rc=scale * rng.uniform(0, 0.3),
                   rq=scale * rng.uniform(0, 0.004), rg=scale * rng.uniform(0, 2.0), rd=scale * rng.uniform(0, 2.0))
        a = X[3:6] + 1j * X[6:9]
        box = bounds.Box(abs(a), rad["ra"], rad["rw"], abs(X[11] + 1j * X[12]), rad["rq"], abs(X[9] + 1j * X[10]),
                         rad["rc"], X[13], rad["rg"], X[14], rad["rd"])
        try:
            b = ex.bounds(box)
        except ArithmeticError:
            skipped += 1                 # box sticks out of the domain of the tail bound
            continue
        f0 = chart.trace(X, tau)
        jac = chart.jacobian(X, tau)
        actual = 0.0
        for _ in range(60):
            Y = sample(rng, X, rad)
            err = chart.trace(Y, tau) - f0 - jac @ (Y - X)
            actual = max(actual, float(np.max(np.hypot(err[:, 0], err[:, 1]))))
        if actual > b["remainder"]:
            violations += 1
            print("VIOLATION", trial, actual, b["remainder"])
        ratios.append(b["remainder"] / max(actual, 1e-300))
    print(count - skipped, "boxes tested,", skipped, "outside the bound domain:", violations,
          "violations; bound / sampled-worst: min %.2f, median %.2f, max %.2f"
          % (min(ratios), float(np.median(ratios)), max(ratios)))
