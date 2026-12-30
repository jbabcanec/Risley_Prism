"""Independent numerical check of the decomposition the spectral stage relies on.

For random settings of the bench class (any speeds, corners of the class included) the exact
ray trace on the rotor torus is Fourier-analysed by quadrature, with no use of the expansion:

    screen(phi) = c_tot + sum_j alpha_j exp(i phi_j) + tones(phi).

Checked against the constants that certified.class_constants() derives from the expansion:
    max |tones|         <= rho
    |alpha_j - a_j|     <= gamma_j      (a_j = paraxial tone)
    |c_tot - c|         <= const
    a_lo_j <= |alpha_j| <= a_hi_j
A single violation is a bug in the expansion or in the bounds.

    python -B test_decomposition.py [COUNT]
"""
import sys

import numpy as np

import certified
import chart


def torus_modes(X, m=12):
    """Exact model sampled on an m^3 grid of rotor angles; returns c_tot, alpha (3,), max |tones|."""
    grid = 2 * np.pi * np.arange(m) / m
    p1, p2, p3 = np.meshgrid(grid, grid, grid, indexing="ij")
    a = X[3:6] + 1j * X[6:9]
    vals = np.zeros((m, m, m), complex)
    for i in range(m):
        # rotate the three tones: phases enter only through a_j exp(i phi_j); W = 0, tau = 0
        block = np.tile(X[:, None], (1, m * m))
        rot = np.stack([a[0] * np.exp(1j * p1[i].ravel()), a[1] * np.exp(1j * p2[i].ravel()), a[2] * np.exp(1j * p3[i].ravel())])
        block[3:6], block[6:9] = rot.real, rot.imag
        out = chart.trace(block, np.array([0.0]))[0]
        vals[i] = (out[0] + 1j * out[1]).reshape(m, m)
    coeff = np.fft.fftn(vals) / m ** 3
    c_tot = coeff[0, 0, 0]
    alpha = np.array([coeff[1, 0, 0], coeff[0, 1, 0], coeff[0, 0, 1]])
    lines = alpha[0] * np.exp(1j * p1) + alpha[1] * np.exp(1j * p2) + alpha[2] * np.exp(1j * p3)
    tones = vals - c_tot - lines
    return c_tot, alpha, float(np.max(abs(tones)))


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(91)
    cls = certified.BENCH
    con = certified.class_constants(cls)
    print("class constants (mm): rho %.6f  gamma %s  const %.6f" % (con["rho"], np.round(con["gamma"], 6), con["const"]))
    print("                      a_lo %s  a_hi %s" % (np.round(con["a_lo"], 4), np.round(con["a_hi"], 4)))
    worst = dict(tone=0.0, gamma=np.zeros(3), const=0.0)
    bad = 0
    for trial in range(count):
        corner = trial % 3 == 0                      # every third draw sits on corners of the class
        pick = (lambda lo, hi: rng.choice([lo, hi])) if corner else (lambda lo, hi: rng.uniform(lo, hi))
        g, d = pick(cls["g_lo"], cls["g_hi"]), pick(cls["d_lo"], cls["d_hi"])
        r = np.array([pick(cls["r_lo"], cls["r_hi"]) for _ in range(3)])
        t = np.array([pick(-cls["t_max"], cls["t_max"]) for _ in range(2)])
        b = np.array([pick(-cls["b_max"], cls["b_max"]) for _ in range(2)])
        theta = np.r_[0, 0, 0, rng.uniform(-np.pi, np.pi, 3), r, t, b, g, d]
        X = chart.from_native(theta, 1.0)
        c_tot, alpha, tone = torus_modes(X)
        a = X[3:6] + 1j * X[6:9]
        c = X[9] + 1j * X[10]
        dg, dc = abs(alpha - a), abs(c_tot - c)
        worst["tone"] = max(worst["tone"], tone)
        worst["gamma"] = np.maximum(worst["gamma"], dg)
        worst["const"] = max(worst["const"], dc)
        ok = tone <= con["rho"] and np.all(dg <= con["gamma"]) and dc <= con["const"] and \
            np.all(abs(alpha) >= con["a_lo"]) and np.all(abs(alpha) <= con["a_hi"])
        if not ok:
            bad += 1
            print("VIOLATION at trial", trial, tone, dg, dc, abs(alpha))
    print(count, "settings:", bad, "violations")
    print("largest seen: tones %.2f um (bound %.2f), line corrections %s um (bounds %s), constant %.2f um (bound %.2f)"
          % (1000 * worst["tone"], 1000 * con["rho"], np.round(1000 * worst["gamma"], 2), np.round(1000 * con["gamma"], 2),
             1000 * worst["const"], 1000 * con["const"]))
