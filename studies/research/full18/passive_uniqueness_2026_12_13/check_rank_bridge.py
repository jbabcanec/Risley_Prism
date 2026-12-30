"""Exact minor for the 17-time rank theorem in rank_bridge.md.

Only coefficients of an analytic limit enter this computation.
Run with Python 3.10 or later. No input records or external packages.
"""
from fractions import Fraction as Q


def hardware_derivatives(indices, levers):
    """Return the five partial derivatives of the six quadratic coefficients."""
    dc = []
    for a in range(5):  # n1, n2, n3, g, d
        dl = []
        for j in range(3):
            change = Q(int(a == 4) + (2-j)*int(a == 3))
            if j < a < 3:
                change -= 3/indices[a]**2
            dl.append(change/levers[j])  # partial log L_j

        derivative = {}
        for j, n in enumerate(indices):
            r = n-1
            derivative[j, j] = (-int(a == j)/r-2*dl[j])/(r*levers[j]**2)
            for i in range(j):
                derivative[i, j] = (-dl[i]-int(a == j)/n-dl[j]) / (
                    levers[i]*n*levers[j]
                )
        dc.append(derivative)
    return dc


def matrix():
    indices = [Q(4, 3), Q(7, 5), Q(3, 2)]
    tangents = [Q(1, 20), Q(1, 10), Q(1, 4)]
    levers = [
        100 + 6*(2-j) + sum((3/n for n in indices[j+1:]), Q(0))
        for j in range(3)
    ]
    dc = hardware_derivatives(indices, levers)
    u, v = [Q(1)]*3, [Q(0)]*3  # columns of rotations are (u,v), (-v,u)
    result = []
    for k in range(17):
        beam = -sum(u[j]/(indices[j]*levers[j]) for j in range(3))
        for axis in (0, 1):
            x, y = (u, [-w for w in v]) if axis == 0 else (v, u)
            row = [1-axis, axis, (1-axis)*beam, axis*beam] + x + y
            row += [-sum(c[i, j]*x[i]*u[j] for i, j in c) for c in dc]
            result.append(row + [k*z for z in row] + [k*k*z for z in y])
        for j, s in enumerate(tangents):
            c, h = (1-s*s)/(1+s*s), 2*s/(1+s*s)
            u[j], v[j] = c*u[j]-h*v[j], h*u[j]+c*v[j]
    return result


def determinant_mod(matrix, prime):
    """Rational entries must have denominators coprime to prime."""
    a = [[z.numerator*pow(z.denominator, -1, prime) % prime for z in row]
         for row in matrix]
    size = len(a)
    assert all(len(row) == size for row in a)
    det = 1
    for j in range(size):
        i = next((i for i in range(j, size) if a[i][j]), None)
        if i is None:
            return 0
        if i != j:
            a[i], a[j] = a[j], a[i]
            det = -det
        det = det*a[j][j] % prime
        for i in range(j+1, size):
            f = a[i][j]*pow(a[j][j], -1, prime)
            a[i] = [(x-f*y) % prime for x, y in zip(a[i], a[j])]
    return det


if __name__ == "__main__":
    rows = matrix()
    assert len(rows) == 34
    det = determinant_mod(rows[:33], 1009)
    if det != 78:
        raise ArithmeticError(f"unexpected determinant residue {det}")
    print("First 33 rows, determinant modulo 1009 =", det)
    # U = [offset(2), beam(2), amplitude-x(3), amplitude-y(3), hardware(5)].
    # At A_j=(1,0), P is U[:,7:10]. Check DP against the independent D²P block.
    for i, row in enumerate(rows):
        if [(i // 2) * z for z in row[22:25]] != row[30:33]:
            raise ArithmeticError(f"speed and phase blocks disagree at row {i}")
    first_nine = [row[:15] + row[22:25] for row in rows[:18]]
    det9 = determinant_mod(first_nine, 1009)
    if det9 != 651:
        raise ArithmeticError(f"unexpected nine-position determinant {det9}")
    print("First nine positions, ordinary Jacobian limit modulo 1009 =", det9)
