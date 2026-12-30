"""Checks behind cubic_theory.md.

1. The two algebraic identities, symbolically.
2. The order rule on the exact lines of the two chosen setups.
3. The look-alike formula against the refitted setups of Table 7 of the manuscript.
4. The glass held at every corner of its window, the other 21 numbers refitted to the exact scan.
5. How far a straight-line prediction reaches along the weakest direction, old and new unknowns.

    python -B check_theory.py
"""
import itertools

import numpy as np
import sympy as sp

import cubic
import direct24
import model24
from one_scan import CROOKED, X0


def identities():
    a, ac, b, bc, Q, Qc, X, Xc, n = sp.symbols("a ac b bc Q Qc X Xc n")
    rho = n - 1

    def dot(u, uc, v, vc):
        return (u * vc + uc * v) / 2

    q1, q1c = Q - rho * a, Qc - rho * ac                   # momentum inside the glass
    kick = (-rho * a * (Q * Qc / (2 * n) + dot(a, ac, Q, Qc) / n - rho * a * ac / (2 * n))
            + rho * b * (q1 * q1c / (2 * n) + dot(b, bc, q1, q1c) + rho * b * bc / 2))
    w, wc = b - a, bc - ac
    bend, bendc = rho * w, rho * wc
    kappa = w + (1 + 1 / n) * a
    sigma = -rho / n * a * ac - rho ** 2 / n * ac * b + rho * b * bc
    sigmac = -rho / n * a * ac - rho ** 2 / n * a * bc + rho * b * bc
    at_rest = kick.subs({Q: 0, Qc: 0})
    first = sp.simplify(sp.expand(kick - (bend * Q * Qc / (2 * n) + bend * kappa * Qc / 2 + sigma * Q / 2 + at_rest)))
    shift = -(dot(a, ac, X, Xc) * (-(rho / n) * (Q + a)) + dot(b, bc, X, Xc) * ((rho / n) * (Q - rho * a) + rho * b))
    second = sp.simplify(sp.expand(shift - (-dot(bend, bendc, X, Xc) * Q / n - bend * kappa * Xc / 2 - sigmac * X / 2)))
    print("1. identities (both must be 0):  direction change", first, "   displacement", second)


def order_rule():
    print("\n2. order rule. For each pair, line at 2N(first) - N(second), divided by A(first)^2 conj A(second), in 1e-5/mm^2")
    for name, x in (("reference", X0), ("tilted", CROOKED)):
        c = cubic.exact_lines(x)
        A = [c[(1, 0, 0)], c[(0, 1, 0)], c[(0, 0, 1)]]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            def ratio(p, q):
                m = [0, 0, 0]
                m[p], m[q] = 2, -1
                return 1e5 * c[tuple(m)] / (A[p] ** 2 * np.conj(A[q]))
            early, late = ratio(i, j), ratio(j, i)
            print("   %-9s prisms %d and %d   earlier prism doubled: %6.3f at %6.1f deg    later prism doubled: %6.3f at %6.1f deg"
                  % (name, i + 1, j + 1, abs(early), np.degrees(np.angle(early)), abs(late), np.degrees(np.angle(late))))


def look_alikes():
    print("\n3. look-alikes of the reference setup when the first glass is changed (refitted values from sens24.log)")
    refit = {0.10: (3.113, 11.599, 8.949), 0.20: (3.762, 11.044, 7.648), -0.10: (1.654, 13.686, 13.539), -0.20: (2.986, 15.920, 18.144)}
    a, b, n, *_ = cubic.parts(X0)
    w, kappa = b[0] - a[0], (b[0] - a[0]) + (1 + 1 / n[0]) * a[0]
    deg = lambda v: np.degrees(np.arctan(abs(v)))
    print("   shift    formula: entrance, exit, wedge (deg)      refitted: entrance, exit, wedge (deg)")
    for s, fitted in refit.items():
        m = n[0] + s
        w2 = w * (n[0] - 1) / (m - 1)
        a2 = (kappa - w2) / (1 + 1 / m)
        print("   %+.2f     %6.2f  %6.2f  %6.2f                    %6.2f  %6.2f  %6.2f" % (s, deg(a2), deg(a2 + w2), deg(w2), *fitted))


def corners():
    print("\n4. exact scan, glass fixed at each corner of the window 1.45 to 1.55, the other 21 numbers refitted")
    for name, truth in (("reference", X0), ("tilted", CROOKED)):
        target = model24.forward(truth)
        out = []
        for glass in itertools.product((1.45, 1.55), repeat=3):
            y = direct24.from_setup(truth)
            y[21:24] = glass
            y, size = direct24.newton(y, target, direct24.BIG + direct24.MIDDLE, stop=1e-4)
            out.append((size, 1000 * np.max(abs(direct24.spots(y) - target)), glass, model24.is_physical(direct24.to_setup(y))))
        worst = max(out)
        print("   %-9s RMS %.3f to %.3f um, largest single error %.3f um, light passes in all: %s"
              % (name, min(out)[0], worst[0], max(o[1] for o in out), all(o[3] for o in out)))


def one_glass():
    print("\n   the same with one glass changed and the other two at their true values: RMS (um) at 1.45 and at 1.55")
    for name, truth in (("reference", X0), ("tilted", CROOKED)):
        target, text = model24.forward(truth), []
        for j in range(3):
            pair = []
            for value in (1.45, 1.55):
                y = direct24.from_setup(truth)
                y[21 + j] = value
                pair.append(direct24.newton(y, target, direct24.BIG + direct24.MIDDLE, stop=1e-4)[1])
            text.append("glass %d: %.3f %.3f" % (j + 1, *pair))
        print("   %-9s %s" % (name, "    ".join(text)))
    for name, truth in (("reference", X0), ("tilted", CROOKED)):
        exact = cubic.exact_lines(truth)
        print("   %-9s the line at -N1, the only one that shows glass 1 to third order: %.2f um" % (name, 1000 * abs(exact[(-1, 0, 0)])))


def reach():
    print("\n5. straight-line reach along the weakest direction, reference setup, 200 spots")
    deg = np.tan(np.deg2rad(1.0))
    old = np.array([1.0] * 3 + [deg] * 12 + [0.01] * 3 + [1.0, 1.0] + [deg] * 2 + [1.0, 1.0])
    new = np.array([1.0] * 3 + [1.0] * 6 + [1.0] * 2 + [deg] * 6 + [0.01, 1.0, 1.0, 1.0] + [0.01] * 3)
    y0 = direct24.from_setup(X0)
    size = 1000 / np.sqrt(400)
    for label, base, scale, f, jac, step in (("old unknowns (slopes)", X0, old, model24.forward, model24.jacobian, 1e-3),
                                             ("new unknowns", y0, new, direct24.spots, direct24.jacobian, 0.5)):
        _, s, vt = np.linalg.svd(size * jac(base) * scale)
        v = vt[-1]
        second = size * (f(base + step * scale * v) + f(base - step * scale * v) - 2 * f(base))
        bend = np.linalg.norm(second) / step ** 2
        print("   %-24s response %.4f um per unit, bending %.3g um per unit^2, straight line good for about %.3g units; share of glass 1 in the direction %.3f"
              % (label, s[-1], bend, 2 * s[-1] / bend, abs(v[15] if label.startswith("old") else v[21])))


if __name__ == "__main__":
    np.seterr(all="ignore")
    identities()
    order_rule()
    look_alikes()
    corners()
    one_glass()
    reach()
