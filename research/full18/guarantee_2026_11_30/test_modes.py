"""Independent numerical check of the combination-tone constants used by the joint stage.

For random settings of the bench class (corners included) the exact ray trace on the rotor torus
is Fourier-analysed by quadrature, with no use of the expansion. Checked against
joint.mode_constants():
    |coefficient of mode k|                         <= bound of mode k, for each of the 24 listed modes
    max |tones - sum of the 24 listed tones|        <= rest
A single violation is a bug in the expansion or in the bounds.

    python -B test_modes.py [COUNT]
"""
import sys

import numpy as np

import certified
import chart
import joint


def torus(X, m=12):
    grid = 2 * np.pi * np.arange(m) / m
    p1, p2, p3 = np.meshgrid(grid, grid, grid, indexing="ij")
    a = X[3:6] + 1j * X[6:9]
    vals = np.zeros((m, m, m), complex)
    for i in range(m):
        block = np.tile(X[:, None], (1, m * m))
        rot = np.stack([a[0] * np.exp(1j * p1[i].ravel()), a[1] * np.exp(1j * p2[i].ravel()), a[2] * np.exp(1j * p3[i].ravel())])
        block[3:6], block[6:9] = rot.real, rot.imag
        out = chart.trace(block, np.array([0.0]))[0]
        vals[i] = (out[0] + 1j * out[1]).reshape(m, m)
    return vals, (p1, p2, p3)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(92)
    cls = certified.BENCH
    mc = joint.mode_constants(cls)
    per = mc["per_slot"]
    m = 12
    print("listed modes:", len(per), " rest bound %.4f um" % (1000 * mc["rest"]))
    worst = {k: 0.0 for k in per}
    worst_rest, bad = 0.0, 0
    for trial in range(count):
        corner = trial % 3 == 0
        pick = (lambda lo, hi: rng.choice([lo, hi])) if corner else (lambda lo, hi: rng.uniform(lo, hi))
        g, d = pick(cls["g_lo"], cls["g_hi"]), pick(cls["d_lo"], cls["d_hi"])
        r = np.array([pick(cls["r_lo"], cls["r_hi"]) for _ in range(3)])
        t = np.array([pick(-cls["t_max"], cls["t_max"]) for _ in range(2)])
        b = np.array([pick(-cls["b_max"], cls["b_max"]) for _ in range(2)])
        theta = np.r_[0, 0, 0, rng.uniform(-np.pi, np.pi, 3), r, t, b, g, d]
        X = chart.from_native(theta, 1.0)
        vals, (p1, p2, p3) = torus(X, m)
        coeff = np.fft.fftn(vals) / m ** 3
        rest = vals - coeff[0, 0, 0]
        for j, p in enumerate((p1, p2, p3)):
            idx = [0, 0, 0]
            idx[j] = 1
            rest = rest - coeff[tuple(idx)] * np.exp(1j * p)
        for k, bound in per.items():
            ck = coeff[k[0] % m, k[1] % m, k[2] % m]
            rest = rest - ck * np.exp(1j * (k[0] * p1 + k[1] * p2 + k[2] * p3))
            worst[k] = max(worst[k], abs(ck))
            if abs(ck) > bound:
                bad += 1
                print("VIOLATION mode", k, abs(ck), bound)
        top = float(np.max(abs(rest)))
        worst_rest = max(worst_rest, top)
        if top > mc["rest"]:
            bad += 1
            print("VIOLATION rest", top, mc["rest"])
    print(count, "settings:", bad, "violations")
    print("rest: largest seen %.4f um, bound %.4f um" % (1000 * worst_rest, 1000 * mc["rest"]))
    for k in sorted(per, key=lambda k: -per[k]):
        print("  mode %s: largest seen %.3f um, bound %.3f um" % (str(k), 1000 * worst[k], 1000 * per[k]))
