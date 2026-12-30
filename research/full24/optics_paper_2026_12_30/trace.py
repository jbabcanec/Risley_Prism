"""Exact ray trace through m rotating wedges with two tilted faces each. Pure numbers.

Unknowns of a setup, in this order (6m + 6 numbers):

    m    signed rates, turns per unit of time
    2m   entrance slopes at time 0:  a1x a1y a2x a2y ...
    2m   exit slopes at time 0
    m    refractive indices
    1    distance d from the last exit vertex to the screen
    1    air gap g between neighboring prisms
    2    slope of the incident ray
    2    offset of the incident ray on the plane L0 before the first vertex

Lengths are in prism thicknesses. The arithmetic also accepts complex numbers, so derivatives can be
taken with a complex step. Outside the physical branch the numbers mean nothing: use physical().
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
L0 = 2.0

TURNS = [0.065, -0.095, 0.035]
ENTRANCE = [0.020, 0.035, -0.030, 0.015, 0.025, -0.020]
EXIT = [0.205, 0.080, 0.110, -0.120, 0.150, 0.095]
INDEX = [1.475, 1.525, 1.500]
BEAM = [0.0175, -0.0262, 2 / 3, -1.0]
REFERENCE = np.array(TURNS + ENTRANCE + EXIT + INDEX + [125 / 3, 8 / 3] + BEAM)     # three prisms


def names(m=3):
    r = range(1, m + 1)
    return ([f"N{j}" for j in r] + [f"a{j}{c}" for j in r for c in "xy"] + [f"b{j}{c}" for j in r for c in "xy"]
            + [f"n{j}" for j in r] + ["d", "g", "s0x", "s0y", "bx", "by"])


def spots(x, times, m=3, h=1.0, l0=L0, angles=None, faces=None):
    """Screen coordinates (X, Y), each of shape (len(times), batch). x is (6m + 6,) or (batch, 6m + 6).
    angles, if given, replaces 2 pi N_j t: a list of m arrays that broadcast with (len(times), batch).
    faces, if given, collects (tests, X, Y) at every face, where every test must be positive."""
    p = np.atleast_2d(x).T
    t = np.asarray(times, float)[:, None]
    sx, sy = p[6 * m + 2], p[6 * m + 3]
    Z = 1 / np.sqrt(1 + sx * sx + sy * sy) + 0 * t
    qx, qy = sx * Z, sy * Z
    X, Y = p[6 * m + 4] + 0 * t, p[6 * m + 5] + 0 * t
    z = -l0 + 0 * X
    vertex = 0.0
    before = 1.0
    for j in range(m):
        turn = 2 * np.pi * t * p[j] if angles is None else angles[j]
        c, s = np.cos(turn), np.sin(turn)
        n = p[5 * m + j]
        for first, after in ((m + 2 * j, n), (3 * m + 2 * j, 1.0)):
            ux, uy = c * p[first] - s * p[first + 1], s * p[first] + c * p[first + 1]
            rx, ry = qx / Z, qy / Z
            den = 1 - ux * rx - uy * ry
            tau = (vertex + ux * X + uy * Y - z) / den
            X, Y, z = X + tau * rx, Y + tau * ry, z + tau
            P = Z - ux * qx - uy * qy
            D = 1 + p[first] ** 2 + p[first + 1] ** 2
            step = after * after - before * before
            rad = P * P + D * step
            mu = step / (P + np.sqrt(rad + 0j if np.any(np.real(rad) < 0) else rad))
            qx, qy, Z = qx - mu * ux, qy - mu * uy, Z + mu
            if faces is not None:
                first_face = j == 0 and first == m
                faces.append(((den, P, rad, Z) + (() if first_face else (tau,)), X, Y))
            before = after
            vertex = vertex + (h if first == m + 2 * j else (p[6 * m + 1] if j < m - 1 else p[6 * m]))
    tau = vertex - z
    if faces is not None:
        faces.append(((tau,), X + tau * qx / Z, Y + tau * qy / Z))
    return X + tau * qx / Z, Y + tau * qy / Z


def physical(x, times, m=3, **kw):
    faces = []
    spots(np.asarray(x, float), times, m, faces=faces, **kw)
    return all(np.all(np.real(v) > 0) and not np.any(np.iscomplex(v)) for tests, _, _ in faces for v in tests)


def footprint(x, times, m=3):
    """Largest distance of the ray from the axis at any of the 2m faces."""
    faces = []
    spots(np.asarray(x, float), times, m, faces=faces)
    return max(float(np.max(np.hypot(X, Y))) for _, X, Y in faces[:-1])


def record(x, times, m=3):
    X, Y = spots(x, times, m)
    return np.stack((X[:, 0], Y[:, 0]), axis=1).ravel()


def jacobian(x, times, m=3):
    """Derivative of the record (x1, y1, x2, y2, ...) in the 6m + 6 unknowns, by a complex step."""
    n = 6 * m + 6
    X, Y = spots(np.asarray(x, float) + 1e-30j * np.eye(n), times, m)
    return np.stack((X.imag, Y.imag), axis=1).reshape(-1, n) / 1e-30


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def check():
    """Against the two earlier ray traces: model24.py (thickness 3, 20 exposures per second) and jets.py."""
    import sys
    sys.path[:0] = [str(HERE.parent / "recover24_2026_12_29"), str(HERE.parent / "timed_positions_2026_12_30")]
    import math
    import jets
    import model24
    t = np.arange(200)
    old = REFERENCE.copy()
    old[:3] *= 20
    old[[18, 19, 22, 23]] *= 3
    print("reference setup passes the ray tests at 200 exposures:", physical(REFERENCE, t))
    print("positions, difference from model24: %.1e" % np.max(np.abs(record(REFERENCE, t) - model24.forward(old) / 3)))
    unit = np.ones(24)
    unit[:3] *= 20
    unit[[18, 19, 22, 23]] *= 3
    J = jacobian(REFERENCE, t)
    print("derivatives, relative difference from model24: %.1e" % (np.max(np.abs(J - model24.jacobian(old) * unit / 3)) / np.max(np.abs(J))))

    def positive(v, where):
        if not v > 0:
            raise ValueError(where)
    num = jets.Numbers(float, math.sqrt, math.cos, math.sin, positive)
    for m in (2, 3):
        x = REFERENCE if m == 3 else np.r_[TURNS[:2], ENTRANCE[:4], EXIT[:4], INDEX[:2], 8 / 3, 8 / 3, BEAM]
        y = x.copy()
        y[:m] *= 2 * np.pi
        worst = max(abs(s[0, 0] - v[k, 0]) for k in range(20) for s, v in zip(jets.path(y, m, 1, num, t0=k), spots(x, np.arange(20), m)))
        print(f"positions of {m} prisms, difference from jets.py: %.1e" % worst)


if __name__ == "__main__":
    check()
