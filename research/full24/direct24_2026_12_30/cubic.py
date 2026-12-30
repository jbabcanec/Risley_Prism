"""The spot of three general wedges to third order in the slopes, line by line.

Vectors in the plane are complex numbers. Rotor j multiplies its slopes by exp(i theta_j), so the
spot is a sum of lines exp(i (m1 theta1 + m2 theta2 + m3 theta3)). This file gives

    exact_lines(x)     the lines of the exact ray trace (a three-angle Fourier transform)
    cubic_lines(x)     the lines of the expansion to third order in the slopes, face by face
    short_lines(x)     the same expansion written with the few combinations that matter
                       (cubic_theory.md, thin prisms in the third-order terms)

    python -B cubic.py        compares them and prints how the difference shrinks with the slopes
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recover24_2026_12_29"))
import model24                                           # noqa: E402
from one_scan import CROOKED, X0                         # noqa: E402

H, L0 = model24.H, model24.L0


def parts(x):
    """Entrance slopes, exit slopes, indices, d, g, incident slope, offset; vectors as complex."""
    x = np.asarray(x, float)
    a = x[3:9:2] + 1j * x[4:9:2]
    b = x[9:15:2] + 1j * x[10:15:2]
    return a, b, x[15:18], x[18], x[19], complex(x[20], x[21]), complex(x[22], x[23])


def exact_lines(x, size=16):
    """Fourier coefficients of the exact spot on a size^3 grid of the three rotor angles."""
    angle = 2 * np.pi * np.arange(size) / size
    t1, t2, t3 = np.meshgrid(angle, angle, angle, indexing="ij")
    batch = np.repeat(np.asarray(x, float)[None, :], size ** 3, axis=0)
    a, b, *_ = parts(x)
    for j, t in enumerate((t1, t2, t3)):
        turn = np.exp(1j * t.ravel())
        batch[:, 3 + 2 * j], batch[:, 4 + 2 * j] = (a[j] * turn).real, (a[j] * turn).imag
        batch[:, 9 + 2 * j], batch[:, 10 + 2 * j] = (b[j] * turn).real, (b[j] * turn).imag
    spot = model24.forward_batch(batch, times=np.zeros(1))
    z = (spot[0] + 1j * spot[1]).reshape(size, size, size)
    c = np.fft.fftn(z) / size ** 3
    out = {}
    for m in np.ndindex(size, size, size):
        key = tuple(k if k < size // 2 else k - size for k in m)
        out[key] = c[m]
    return out


class Series:
    """Polynomial in the slopes, up to third order, with one coefficient per line and order."""

    def __init__(self, terms=None):
        self.t = terms or {}

    def __add__(self, other):
        out = dict(self.t)
        for k, v in other.t.items():
            out[k] = out.get(k, 0) + v
        return Series(out)

    def __sub__(self, other):
        return self + other * -1

    def __mul__(self, other):
        if not isinstance(other, Series):
            return Series({k: v * other for k, v in self.t.items()})
        out = {}
        for (o1, m1), v1 in self.t.items():
            for (o2, m2), v2 in other.t.items():
                if o1 + o2 <= 3:
                    key = (o1 + o2, (m1[0] + m2[0], m1[1] + m2[1], m1[2] + m2[2]))
                    out[key] = out.get(key, 0) + v1 * v2
        return Series(out)

    __rmul__ = __mul__

    def conj(self):
        return Series({(o, (-m[0], -m[1], -m[2])): np.conj(v) for (o, m), v in self.t.items()})

    def order(self, wanted):
        return Series({k: v for k, v in self.t.items() if k[0] == wanted})

    def lines(self):
        out = {}
        for (_, m), v in self.t.items():
            out[m] = out.get(m, 0) + v
        return out


def dot(u, v):
    return 0.5 * (u * v.conj() + u.conj() * v)


def rotor(j, value):
    m = [0, 0, 0]
    m[j] = 1
    return Series({(1, tuple(m)): value})


def cubic_lines(x):
    """Third-order expansion, face by face. Position of a face crossing and momentum both expanded."""
    a, b, n, d, g, s0, p = parts(x)
    zero = (0, 0, 0)
    q = Series({(1, zero): s0}) - Series({(3, zero): 0.5 * s0 * abs(s0) ** 2})    # transverse momentum in air
    v = Series({(1, zero): s0})                                                   # slope of the ray
    pos = Series({(0, zero): p, (1, zero): L0 * s0})                              # position at the vertex plane
    gaps = [g, g, d]
    for j in range(3):
        for face in range(2):
            s = rotor(j, a[j] if face == 0 else b[j])
            before, after = (1.0, n[j]) if face == 0 else (n[j], 1.0)
            q1 = q.order(1)
            jump = after - before
            mu3 = dot(q1, q1) * (1 / (2 * before * after)) + dot(s, q1) * (1 / after) + dot(s, s) * ((before - after) / (2 * after))
            q = q - s * jump - s * mu3 * jump
            new1 = q.order(1)
            v_new = q * (1 / after) + new1 * dot(new1, new1) * (1 / (2 * after ** 3))
            height = dot(s, pos) + dot(s, pos.order(0)) * dot(s, v.order(1))      # crossing height above the vertex plane
            pos = pos + height * (v - v_new)
            v = v_new
            pos = pos + v * (H if face == 0 else gaps[j])
    return pos.lines(), pos


def combinations(x):
    """The numbers the scan shows: bends q_j, shape numbers kappa_j, lever arms, straight beam."""
    a, b, n, d, g, s0, p = parts(x)
    w = b - a
    q = (n - 1) * w
    kappa = w + (1 + 1 / n) * a
    lever = np.array([d + 2 * g + H / n[1] + H / n[2], d + g + H / n[2], d])
    return q, kappa, lever


def short_lines(x):
    """Third-order lines from the short formula of cubic_theory.md (visible lines only)."""
    a, b, n, d, g, s0, p = parts(x)
    q, kappa, lever = combinations(x)
    zero = (0, 0, 0)
    Q = Series({(1, zero): s0})                              # momentum arriving at prism j
    X = Series({(0, zero): p, (1, zero): L0 * s0})           # position arriving at prism j
    out = Series()
    for j in range(3):
        qj, kj = rotor(j, q[j]), rotor(j, kappa[j])
        out = out + (qj * dot(Q, Q) * (1 / (2 * n[j])) + 0.5 * qj * kj * Q.conj()) * lever[j]
        out = out - dot(qj, X) * Q * (1 / n[j]) - 0.5 * qj * kj * X.conj()
        X = X + Q * (H / n[j])
        Q = Q + qj
        length = g if j < 2 else d
        out = out + 0.5 * dot(Q, Q) * Q * length
        X = X + Q * length
    return out.lines()


HIDDEN = {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}


def scaled(x, f):
    y = np.asarray(x, float).copy()
    y[3:15] *= f
    y[20:22] *= f
    return y


def main():
    for name, setup in (("reference", X0), ("tilted", CROOKED)):
        print(f"\n{name} setup: largest difference over all lines, exact minus third order (um)")
        last = None
        for f in (1.0, 0.5, 0.25, 0.125):
            y = scaled(setup, f)
            exact = exact_lines(y)
            full, _ = cubic_lines(y)
            worst = max(abs(exact[m] - full.get(m, 0)) for m in exact)
            print("   slopes times %.3f   %12.6g   shrinks by %s" % (f, 1000 * worst, "" if last is None else "%.1f" % (last / worst)))
            last = worst
        exact, full, short = exact_lines(setup), cubic_lines(setup)[0], short_lines(setup)
        rows = sorted((m for m in exact if abs(exact[m]) > 2e-3), key=lambda m: -abs(exact[m]))
        print("   line (m1,m2,m3)     exact um     third order   short formula")
        for m in rows[:36]:
            shown = "%12.3f" % (1000 * abs(short[m])) if m in short and m not in HIDDEN else "      (main)" if m in HIDDEN else "           -"
            print("   %-16s %12.3f  %12.3f  %s" % (m, 1000 * abs(exact[m]), 1000 * abs(full.get(m, 0)), shown))


if __name__ == "__main__":
    main()
