"""Exact Taylor minors for 17 and 9 distinct times, as proved in clocks.md.

Uses only analytic coefficients and rational arithmetic, no scan input.
"""
from fractions import Fraction as Q

from check_rank_bridge import determinant_mod, hardware_derivatives


def jet_matrix():
    """Taylor coefficients at z=0, 17 x rows then 16 y rows."""
    indices = [Q(4, 3), Q(7, 5), Q(3, 2)]
    speeds = [1, 5, 25]
    offsets = [Q(j+1, 10) for j in range(3)]  # A_j=(1,offsets[j])
    levers = [
        100 + 6*(2-j) + sum((3/n for n in indices[j+1:]), Q(0))
        for j in range(3)
    ]
    dc = hardware_derivatives(indices, levers)
    # cos[k][j], sin[k][j] are the z^k coefficients at frequency speeds[j].
    cos, sin = [[Q(1)]*3], [[Q(0)]*3]
    for degree in range(1, 17):
        u, v = cos[-1], sin[-1]
        cos.append([-s*y/degree for s, y in zip(speeds, v)])
        sin.append([s*x/degree for s, x in zip(speeds, u)])
    x = [[a-b*t for a, b, t in zip(u, v, offsets)] for u, v in zip(cos, sin)]
    y = [[b+a*t for a, b, t in zip(u, v, offsets)] for u, v in zip(cos, sin)]
    result = []
    for axis in (0, 1):
        prev = [Q(0)]*15
        for k in range(17-axis):
            beam = -sum(x[k][j]/(indices[j]*levers[j]) for j in range(3))
            a, b = (cos[k], [-w for w in sin[k]]) if axis == 0 else (sin[k], cos[k])
            unit = int(k == 0)
            row = [unit*(1-axis), unit*axis, (1-axis)*beam, axis*beam] + a + b
            p = x if axis == 0 else y
            row += [-sum(c[i, j] * p[r][i] * x[k-r][j]
                         for i, j in c for r in range(k+1)) for c in dc]
            # The last 18 columns are z U and z^2 P, with P_j = (-y_j, x_j).
            phase = [Q(0)]*3
            if k >= 2:
                phase = x[k-2] if axis == 1 else [-v for v in y[k-2]]
            result.append(row + prev + phase)
            prev = row
    return result


if __name__ == "__main__":
    rows = jet_matrix()
    det = determinant_mod(rows, 1009)
    if det != 23:
        raise ArithmeticError(f"unexpected determinant residue {det}")
    print("17-time Taylor coefficient determinant modulo 1009 =", det)

    # [z^k](z P) = [z^(k+1)](z^2 P). The x and y blocks start at 0 and 17.
    nine = [rows[j+k][:15] + rows[j+k+1][-3:]
            for j in (0, 17) for k in range(9)]
    det9 = determinant_mod(nine, 1009)
    if det9 != 32:
        raise ArithmeticError(f"unexpected determinant residue {det9}")
    print("9-time Taylor coefficient determinant modulo 1009 =", det9)
