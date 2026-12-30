"""The fan law, checked numerically.

Statement. For every setting whose beam passes all three wedges, and every time t,

    spot(t) = b + T(t) q0 + C1(t) u1(t) + C2(t) u2(t) + C3(t) u3(t)

where b is the beam offset, q0 the launch direction (transverse part of the unit direction),
u_i(t) the slope vector of the exit face of wedge i (it points to the thick side of the wedge
and turns with it), and T, C1, C2, C3 are POSITIVE real numbers. So the spot, seen from b, always
lies inside the fan (convex cone) spanned by the beam direction and the three wedge directions.
No size of any optical quantity enters the fan: not the wedge angles, not the glass, not the
distances. Only the directions do.

Proof (three lines, from the ray trace itself). Refraction at the exit face of wedge i changes
the transverse direction by q_i = q_{i-1} + kappa_i u_i with kappa_i = (n^2-1)/(I + root) > 0.
Refraction at an entry face does not change it. Between faces the ray moves by a positive
multiple of its current transverse direction (path length over axial direction cosine). Add up:
every piece of the path is a positive multiple of q0 + sum of the kicks made so far.  QED

This script evaluates T and C_i from the pieces of the ray trace and checks the identity and
the signs on random settings of the whole original prior.

    python -B fan_law.py [count] [seed]
"""
import sys

import numpy as np

TIMES = np.arange(200) / 20


def pieces(x, times=TIMES):
    """Trace one setting (vector in the units of blind_fit). Returns spot (complex), b, q0,
    u (3 x N complex), T (N), C (3 x N), and whether the beam passes everywhere."""
    f, r, p, n = x[0:3], x[3:6], x[6:9], x[9:12]
    d, g = x[12], x[13]
    t = x[14] + 1j * x[15]
    b = x[16] + 1j * x[17]
    q0 = t / np.sqrt(1 + abs(t) ** 2)
    q = np.full(len(times), q0, dtype=complex)
    pos = np.full(len(times), b + 6 * t, dtype=complex)
    weight_q0 = np.full(len(times), 6 / np.sqrt(1 - abs(q0) ** 2))      # T so far
    kicks, weights = [], []
    ok = np.ones(len(times), bool)
    us = []
    for j in range(3):
        u = r[j] * np.exp(1j * (2 * np.pi * f[j] * times + p[j]))
        us.append(u)
        h = np.sqrt(n[j] ** 2 - abs(q) ** 2)
        inc = h - (u.conjugate() * q).real
        disc = inc ** 2 - (1 + r[j] ** 2) * (n[j] ** 2 - 1)
        root = np.sqrt(np.maximum(disc, 0.0))
        kappa = (n[j] ** 2 - 1) / (inc + root)
        glass = (3 + (u.conjugate() * pos).real) / inc                 # displacement = glass * q
        internal = h * glass
        gap = d if j == 2 else g
        remaining = 3 + gap - internal
        qn = q + kappa * u
        dz = h - kappa
        air = remaining / dz                                           # displacement = air * qn
        ok &= (inc > 0) & (disc >= 1e-10) & (dz > 0) & (internal > 0) & (remaining > 0)
        pos = pos + glass * q + air * qn
        weight_q0 = weight_q0 + glass + air
        weights = [w + glass + air for w in weights]                   # earlier kicks ride along
        kicks.append(kappa)
        weights.append(air.copy())                                     # this kick: only the air part
        q = qn
    C = np.array([k * w for k, w in zip(kicks, weights)])
    return pos, b, q0, np.array(us), weight_q0, C, ok


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261205
    rng = np.random.default_rng(seed)
    low = np.array([-3.5] * 3 + [-18.0] * 3 + [-18.0] * 3 + [1.3] * 3 + [50, 2, -25, -25, -5, -5])
    high = -low
    high[9:12], high[12], high[13] = 1.8, 200, 15
    worst_identity, smallest, checked, ratio = 0.0, np.inf, 0, []
    while checked < count:
        native = rng.uniform(low, high)
        x = native.copy()
        x[3:6] = np.tan(np.deg2rad(native[3:6]))
        x[6:9] = np.deg2rad(native[6:9])
        x[14:16] = np.tan(np.deg2rad(native[14:16]))
        spot, b, q0, u, T, C, ok = pieces(x)
        if not ok.all():
            continue
        checked += 1
        rebuilt = b + T * q0 + np.sum(C * u, axis=0)
        worst_identity = max(worst_identity, float(np.max(abs(rebuilt - spot))))
        smallest = min(smallest, float(T.min()), float(C.min()))
        ratio.append(float(np.max(C.max(axis=1) / C.min(axis=1))))
    print("settings checked: %d (all 200 times each), whole original prior" % checked)
    print("largest |spot - (b + T q0 + sum C_i u_i)|: %.2e mm" % worst_identity)
    print("smallest of all the factors T, C_i: %.4f (the law says positive)" % smallest)
    print("how much a factor C_i changes during a scan (largest over smallest): median %.2f, largest %.2f"
          % (np.median(ratio), max(ratio)))


if __name__ == "__main__":
    main()
