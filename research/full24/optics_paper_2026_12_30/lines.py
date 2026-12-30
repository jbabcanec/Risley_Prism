"""The lines of a scan: the spot is a sum of circles exp(2 pi i (m1 N1 + m2 N2 + m3 N3) t).

Computes the exact amplitudes for the reference setup with a Fourier transform over the three rotor
angles and compares them with the third-order expansion twice: the short formula of third_order.md, which
is Eq. (7) of the paper, and the full expansion of cubic_theory.md with the glass thickness in every term.
Adds the spectrum of one simulated scan of 200 exposures with errors of up to 0.00183 per coordinate.

    python -B lines.py        writes lines.json
"""
import sys

import numpy as np

import trace
from trace import HERE, REFERENCE

sys.path.insert(0, str(HERE.parent / "direct24_2026_12_30"))
import cubic                                              # noqa: E402

EPS = 5.5 / 3000


def torus_lines(x, size=16):
    a = 2 * np.pi * np.arange(size) / size
    t1, t2, t3 = (g.ravel()[:, None] for g in np.meshgrid(a, a, a, indexing="ij"))
    X, Y = trace.spots(x, np.zeros(size ** 3), angles=[t1, t2, t3])
    c = np.fft.fftn((X + 1j * Y).reshape(size, size, size)) / size ** 3
    out = {}
    for key in np.ndindex(size, size, size):
        out[tuple(k if k < size // 2 else k - size for k in key)] = c[key]
    return out


def noisy(x, seed=20261229):
    """Rounded to a grid of 1/3000 and moved by up to 5 steps, as in the blind test."""
    r = trace.record(x, np.arange(200))
    rng = np.random.default_rng(seed)
    return (np.round(3000 * r) + rng.integers(-5, 6, r.shape)) / 3000


def main():
    from third_order import formula
    x = REFERENCE
    short = formula(x)[1]
    exact = torus_lines(x)
    finer = torus_lines(x, 24)
    print("change of any line when the grid goes from 16 to 24 angles: %.1e" % max(abs(exact[k] - finer[k]) for k in exact if max(map(abs, k)) < 8))
    old = x.copy()                                        # units of cubic.py: thickness 3, 20 exposures per second
    old[:3] *= 20
    old[[18, 19, 22, 23]] *= 3
    third = {k: v / 3 for k, v in cubic.cubic_lines(old)[0].items()}
    N = x[:3]
    rows = []
    for k, v in exact.items():
        if abs(v) > 2e-5:
            f = float(np.dot(k, N))
            rows.append(dict(line=k, frequency=f - round(f), amplitude=abs(v), third_order=abs(third.get(k, 0)), formula=float(abs(short.get(k, 0)))))
    rows.sort(key=lambda r: -r["amplitude"])
    print("error level per coordinate %.5f, that is sqrt(2) times this for a complex amplitude: %.5f" % (EPS, 2 ** 0.5 * EPS))
    print("line, frequency, exact amplitude, full third order, short formula (third-order part only)")
    for r in rows[:42]:
        print("  %-12s %8.3f %12.6f %12.6f %12.6f" % (tuple(r["line"]), r["frequency"], r["amplitude"], r["third_order"], r["formula"]))
    above = [r for r in rows if r["amplitude"] > EPS]
    print("lines above the error level:", len(above), " of these beyond third order:", sum(1 for r in above if not r["third_order"]))
    # the pair test for the order of the prisms
    A = [exact[k] for k in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    print("line at 2 N_i - N_j divided by A_i^2 conj(A_j): size times 1000, angle in degrees")
    order = []
    for i in range(3):
        for j in range(3):
            if i != j:
                k = [0, 0, 0]
                k[i] += 2
                k[j] -= 1
                v = exact[tuple(k)] / (A[i] ** 2 * np.conj(A[j]))
                order.append(dict(i=i + 1, j=j + 1, size=1000 * abs(v), angle=float(np.degrees(np.angle(v)))))
                print("   i=%d j=%d  %8.4f %8.1f   %s" % (i + 1, j + 1, 1000 * abs(v), np.degrees(np.angle(v)), "i before j" if i < j else ""))
    data = noisy(x)
    z = data[0::2] + 1j * data[1::2]
    w = np.hanning(202)[1:-1]
    freq = np.linspace(-0.5, 0.5, 2001)
    spectrum = np.abs(np.exp(-2j * np.pi * np.outer(freq, np.arange(200))) @ (w * z)) / w.sum()
    trace.save("lines.json", dict(rows=rows, order=order, eps=EPS, scan=data.tolist(), frequency=freq.tolist(), spectrum=spectrum.tolist()))


if __name__ == "__main__":
    main()
