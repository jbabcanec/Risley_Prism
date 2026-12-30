"""How much the lines of the reference scan change with the glass at fixed deviation and shape.

The deviation (n - 1) w and the shape b + a / n of one prism are kept while its index goes from 1.475,
1.525 or 1.500 to 1.45 and to 1.55. The lines are Fourier coefficients of the exact ray trace in the
three rotor angles. Changes of the center and of the three circles are left out, because a small change
of deviation and position makes up for them.

    python -B index_lines.py
"""
import numpy as np

import trace
from trace import REFERENCE

SIZE = 16


def lines(x):
    a = 2 * np.pi * np.arange(SIZE) / SIZE
    angles = [g.ravel()[:, None] for g in np.meshgrid(a, a, a, indexing="ij")]
    X, Y = trace.spots(x, np.zeros(SIZE ** 3), angles=angles)
    return np.fft.fftn((X + 1j * Y).reshape(SIZE, SIZE, SIZE)) / SIZE ** 3


def same_deviation_and_shape(x, j, n):
    x = x.copy()
    a, b = complex(*x[3 + 2 * j:5 + 2 * j]), complex(*x[9 + 2 * j:11 + 2 * j])
    old = x[15 + j]
    deviation, shape = (old - 1) * (b - a), b + a / old
    w = deviation / (n - 1)
    a = (shape - w) / (1 + 1 / n)
    b = a + w
    x[3 + 2 * j:5 + 2 * j], x[9 + 2 * j:11 + 2 * j], x[15 + j] = (a.real, a.imag), (b.real, b.imag), n
    return x


def main():
    base = lines(REFERENCE)
    main_lines = {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}
    for j in range(3):
        for n in (1.45, 1.55):
            change = np.abs(lines(same_deviation_and_shape(REFERENCE, j, n)) - base)
            rows = sorted(((change[k], tuple(int(q) if q < SIZE // 2 else int(q) - SIZE for q in k)) for k in np.ndindex(change.shape)), reverse=True)
            rows = [r for r in rows if r[1] not in main_lines][:3]
            print("prism %d, index %.3f to %.2f:" % (j + 1, REFERENCE[15 + j], n), "  ".join("%s %.2e" % (k, v) for v, k in rows))


if __name__ == "__main__":
    main()
