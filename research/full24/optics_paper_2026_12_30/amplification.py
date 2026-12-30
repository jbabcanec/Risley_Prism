"""Worst-case error amplification of each quantity of a setup, and its dependence on the beam.

Two setups that fit the same scan within eps per coordinate have predicted positions that differ by at
most 2 eps per coordinate. To first order the difference v of their unknowns satisfies |J v| <= 2 eps in
every coordinate, J being the derivative of the scan. The amplification of a quantity u is

    rho(u) = max { grad u . v :  |J v| <= 1 in every coordinate },

a linear program. A setup that fits within eps therefore has u within 2 rho eps of the true value, and
the midpoint of the range of all such setups is within rho eps of it, in the linear approximation. Both
bounds are attained when the data lie midway between two predictions. For the errors of a given scan the
range is narrower.

Third-order theory for the first index (cubic_theory.md): at fixed bend q_1 and fixed shape the index
appears in one line only, at -N_1, with amplitude |q_1| |X_1| |s_0| / (2 n_1), where X_1 is the position
of the beam at the first vertex and s_0 its slope. A coordinate change of at most 1 then allows a change
of the index by about 2 n_1^2 / (|q_1| |X_1| |s_0|). The column "formula" is this number.

    python -B amplification.py table      amplification of every quantity at three beam directions
    python -B amplification.py tilt       amplification of the three indices against the beam tilt
    python -B amplification.py known      the same for the reference beam when some unknowns are measured separately
    python -B amplification.py exact      comparison of the first-order values with exactly traced setups
"""
import sys

import numpy as np
from scipy.optimize import linprog

import trace
from trace import REFERENCE

T = np.arange(200)
EPS = 5.5 / 3000
UNIT = REFERENCE[20:22] / np.hypot(*REFERENCE[20:22])     # direction of the reference beam tilt
STACK = trace.L0 + 1 + 8 / 3 + 0.5                        # from the launch plane to the middle of the second prism


def beam(tilt_degrees, offset, at_first=False):
    """Reference prisms, beam tilted by the given angle. offset is the displacement along the tilt
    direction on the launch plane, or at the first vertex if at_first is set. "center" lets the
    undeviated beam cross the axis in the middle of the second prism."""
    x = REFERENCE.copy()
    slope = np.tan(np.radians(tilt_degrees)) * UNIT
    x[20:22] = slope
    x[22:24] = -STACK * slope if offset == "center" else offset * UNIT - (trace.L0 * slope if at_first else 0)
    return x


def formula(x):
    q = (x[15] - 1) * np.hypot(*(x[9:11] - x[3:5]))
    strength = q * np.hypot(*(x[22:24] + trace.L0 * x[20:22])) * np.hypot(*x[20:22])
    return 2 * x[15] ** 2 / strength if strength else np.inf


def factors(x, gradients, times=T, known=()):
    """The amplification of each quantity. Unknowns listed in `known` are held at their true values."""
    free = [i for i in range(24) if i not in known]
    J = trace.jacobian(x, times)[:, free]
    scale = np.linalg.norm(J, axis=0)
    if np.min(scale) == 0:
        return [np.inf] * len(gradients)
    Qm, R = np.linalg.qr(J / scale)
    s = np.linalg.svd(R, compute_uv=False)
    if s[-1] < 1e-11 * s[0]:
        return [np.inf] * len(gradients)
    A = np.vstack((Qm, -Qm))
    out = []
    for g in gradients:
        c = np.linalg.solve(R.T, np.asarray(g)[free] / scale)
        size = np.linalg.norm(c)
        r = linprog(-c / size, A_ub=A, b_ub=np.ones(len(A)), bounds=[(None, None)] * len(c), method="highs", options=dict(time_limit=20))
        if r.status != 0:
            raise RuntimeError(r.message)
        out.append(-r.fun * size)
    return out


def unit(i):
    g = np.zeros(24)
    g[i] = 1
    return g


def bend(x, j):
    """Relative change of |q_j| = (n_j - 1) |b_j - a_j|, and relative change of the wedge |b_j - a_j|."""
    a, b, n = x[3 + 2 * j:5 + 2 * j], x[9 + 2 * j:11 + 2 * j], x[15 + j]
    w = b - a
    g = np.zeros(24)
    g[9 + 2 * j:11 + 2 * j], g[3 + 2 * j:5 + 2 * j] = w / (w @ w), -w / (w @ w)
    h = g.copy()
    h[15 + j] = 1 / (n - 1)
    return h, g


def table():
    print("amplification rho per unit of coordinate error (lengths in thicknesses), 200 exposures")
    print("a setup that fits within eps per coordinate differs from the true one by at most 2 rho eps, to first order")
    cases = {"reference beam, 1.8 deg": REFERENCE, "5 deg": beam(5, 1.2018504), "10 deg, offset 8/3": beam(10, 8 / 3), "10 deg, centered": beam(10, "center")}
    result = {}
    for name, x in cases.items():
        print(f"{name}: light passes {trace.physical(x, T)}, farthest point on a face {trace.footprint(x, T):.2f}")
        g = [unit(i) for i in range(24)] + [q for j in range(3) for q in bend(x, j)]
        r = factors(x, g)
        groups = {"rates": max(r[0:3]), "entrance slopes": max(r[3:9]), "exit slopes": max(r[9:15]),
                  "index 1": r[15], "index 2": r[16], "index 3": r[17], "screen distance": r[18], "gap": r[19],
                  "incident slope": max(r[20:22]), "offset": max(r[22:24])}
        for j in range(3):
            groups[f"bend {j + 1}, relative"], groups[f"wedge {j + 1}, relative"] = r[24 + 2 * j], r[25 + 2 * j]
        groups["screen distance, relative"] = r[18] / x[18]
        for k, v in groups.items():
            print("    %-26s rho %10.4g     2 rho eps at eps = 0.00183: %.3g" % (k, v, 2 * v * EPS))
        result[name] = dict(groups, single=dict(zip(trace.names(), r[:24])), footprint=trace.footprint(x, T))
    trace.save("amplification.json", result)


def tilt():
    result = {}
    cases = {"1 at the first vertex": (1.0, True), "2 at the first vertex": (2.0, True), "4 at the first vertex": (4.0, True),
             "-2 at the first vertex": (-2.0, True), "-3 at the first vertex": (-3.0, True), "8/3 at the launch plane": (8 / 3, False), "centered": ("center", False)}
    for offset, (value, at_first) in cases.items():
        rows = []
        for angle in (0.0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12):
            x = beam(angle, value, at_first)
            if not trace.physical(x, T):
                print(offset, angle, "light does not pass")
                continue
            r = factors(x, [unit(15), unit(16), unit(17)])
            rows.append([angle, *r, trace.footprint(x, T), formula(x)])
        result[offset] = rows
        print("displacement", offset, "   columns: tilt (deg), rho of the three indices, farthest point on a face, formula for index 1, ratio")
        for q in rows:
            print("   %5.2f  %10.4g %10.4g %10.4g   %6.2f  %10.4g  %6.2f" % (*q, q[1] / q[5]))
    trace.save("tilt.json", result)


def known():
    sets = {"nothing": (), "three indices": (15, 16, 17), "screen distance": (18,), "gap": (19,), "screen distance and gap": (18, 19),
            "indices, screen distance and gap": (15, 16, 17, 18, 19), "beam": (20, 21, 22, 23)}
    names = [f"{k} {j}" for j in (1, 2, 3) for k in ("deviation", "wedge")] + ["screen", "gap", "index 1", "index 2", "index 3"]
    result = {}
    for label, x in (("reference beam, 1.8 deg", REFERENCE), ("10 deg, offset 8/3", beam(10, 8 / 3))):
        print(label + ": amplification rho when the unknowns on the left are known exactly (relative for deviation, wedge and screen)")
        print("   %-34s" % "known" + " ".join("%11s" % n for n in names))
        for name, held in sets.items():
            g = [q for j in range(3) for q in bend(x, j)] + [unit(18) / x[18], unit(19), unit(15), unit(16), unit(17)]
            open_ones = [i for i, q in enumerate(g) if any(q[k] for k in range(24) if k not in held)]
            r = dict(zip(open_ones, factors(x, [g[i] for i in open_ones], known=held)))
            row = [r.get(i, 0.0) for i in range(len(g))]
            print("   %-34s" % name + " ".join("%11.4g" % v for v in row))
            result.setdefault(label, {})[name] = dict(zip(names, row))
    trace.save("known.json", result)


def to_setup(y):
    """Setup from the numbers of the third-order theory: the slopes of the faces of each prism are replaced by its
    deviation (n - 1)(b - a) and its shape b + a / n. In these coordinates setups with nearly equal scans lie
    almost on straight lines."""
    x = np.array(y)
    for j in range(3):
        n = y[15 + j]
        w = y[3 + 2 * j:5 + 2 * j] / (n - 1)
        a = (y[9 + 2 * j:11 + 2 * j] - w) / (1 + 1 / n)
        x[3 + 2 * j:5 + 2 * j], x[9 + 2 * j:11 + 2 * j] = a, a + w
    return x


def from_setup(x):
    y = np.array(x, float)
    for j in range(3):
        a, b, n = x[3 + 2 * j:5 + 2 * j], x[9 + 2 * j:11 + 2 * j], x[15 + j]
        y[3 + 2 * j:5 + 2 * j], y[9 + 2 * j:11 + 2 * j] = (n - 1) * (b - a), b + a / n
    return y


def closest(x, j, value):
    """The largest coordinate change of the scan of x when index j is held at another value and the other 23 unknowns
    are adjusted so that it becomes as small as possible. Exact ray trace, a sequence of linear programs. The result
    belongs to an explicit setup, so the true minimum is at most this large."""
    F = trace.record(x, T)
    y = from_setup(x)
    y[15 + j] = value
    free = [i for i in range(24) if i != 15 + j]
    change = lambda z: float(np.max(np.abs(trace.record(to_setup(z), T) - F)))
    best, part = change(y), 1.0
    for _ in range(40):
        r = trace.record(to_setup(y), T) - F
        D = np.array([to_setup(y + 1e-30j * e).imag / 1e-30 for e in np.eye(24)]).T
        J = (trace.jacobian(to_setup(y), T) @ D)[:, free]
        scale = np.linalg.norm(J, axis=0)
        Qm, R = np.linalg.qr(J / scale)
        ones = np.ones((len(r), 1))
        lp = linprog(np.r_[np.zeros(23), 1], A_ub=np.block([[Qm, -ones], [-Qm, -ones]]), b_ub=np.r_[-r, r] / best,
                     bounds=[(None, None)] * 23 + [(0, None)], method="highs", options=dict(time_limit=20))
        if lp.status != 0:
            raise RuntimeError(lp.message)
        step = np.linalg.solve(R, lp.x[:23] * best) / scale
        while True:
            z = y.copy()
            z[free] += part * step
            new = change(z)
            if new < best or part < 1e-6:
                break
            part /= 2
        if new >= best:
            break
        done = best - new < 1e-4 * best
        y, best, part = z, new, min(1.0, 2 * part)
        if done:
            break
    return best, to_setup(y)


def exact():
    print("one index is held at a wrong value and the other 23 unknowns are adjusted: smallest possible value of the")
    print("largest coordinate change, to first order (index change divided by rho) and with the exact ray trace")
    result = []
    for name, x in (("1.8 deg", REFERENCE), ("5 deg", beam(5, 1.2018504)), ("10 deg", beam(10, 8 / 3))):
        rho = factors(x, [unit(15), unit(16), unit(17)])
        for j in range(3):
            for value in (1.45, 1.55):
                best, z = closest(x, j, value)
                first = abs(value - x[15 + j]) / rho[j]
                print("   beam %-8s index %d from %.3f to %.2f   first order %.3e   exact %.3e   exact / first order %.3f   exact / eps %.4f   ray passes %s"
                      % (name, j + 1, x[15 + j], value, first, best, best / first, best / EPS, trace.physical(z, T)))
                result.append(dict(beam=name, prism=j + 1, true=float(x[15 + j]), held=value, first_order=first, exact=best, setup=z.tolist()))
    ratio = [r["exact"] / r["first_order"] for r in result]
    print("ratio of the two numbers: %.3f to %.3f" % (min(ratio), max(ratio)))
    trace.save("exact.json", result)


if __name__ == "__main__":
    {"table": table, "tilt": tilt, "known": known, "exact": exact}[sys.argv[1]]()
