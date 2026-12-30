"""Rank of two output differentials over a single degree-32 Snell tower.

Exact integer matrix arithmetic modulo 1009. No scan input or ray sampling.
See unordered.md for how this proves a characteristic-zero rank statement.
"""
import numpy as np


P = 1009
SIZE = 32
DIM = 14
I = np.eye(SIZE, dtype=np.int64)


def inverse(a):
    """Invert a multiplication matrix modulo P, rejecting every nonunit."""
    m = np.concatenate((a, I), axis=1) % P
    for j in range(SIZE):
        i = next((i for i in range(j, SIZE) if m[i, j]), None)
        if i is None:
            raise ArithmeticError("zero divisor in the specialization")
        m[[i, j]] = m[[j, i]]
        m[j] = (m[j] * pow(int(m[j, j]), -1, P)) % P
        col = m[:, j:j+1].copy()
        col[j] = 0
        m = (m - col * m[j]) % P
    result = m[:, SIZE:]
    if not np.array_equal((a @ result) % P, I):
        raise ArithmeticError("inverse verification failed")
    return result


class Dual:
    """Value as a multiplication matrix, differential as 14 tower elements."""

    def __init__(self, value, diff=None):
        self.a = value % P
        self.d = np.zeros((SIZE, DIM), dtype=np.int64) if diff is None else diff % P

    @staticmethod
    def cast(x):
        return x if isinstance(x, Dual) else Dual(x * I)

    def __neg__(self):
        return Dual(-self.a, -self.d)

    def __add__(self, other):
        b = Dual.cast(other)
        return Dual(self.a + b.a, self.d + b.d)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-Dual.cast(other))

    def __rsub__(self, other):
        return Dual.cast(other) - self

    def __mul__(self, other):
        b = Dual.cast(other)
        return Dual(self.a @ b.a, self.a @ b.d + b.a @ self.d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = Dual.cast(other)
        inv = inverse(b.a)
        value = (inv @ self.a) % P
        return Dual(value, inv @ ((self.d - value @ b.d) % P))


def root(x, level):
    """Adjoin R with R²=x, basis (old, R*old). Identity on later factors."""
    n = 1 << level
    a = x.a[:n, :n]
    if not np.array_equal(x.a, np.kron(I[:SIZE//n, :SIZE//n], a)) or x.d[n:].any():
        raise ArithmeticError("radicand uses a later root")
    z = np.zeros_like(a)
    r = np.block([[z, a], [I[:n, :n], z]])
    h = SIZE // (2*n)
    r = np.kron(I[:h, :h], r)
    if not np.array_equal((r @ r) % P, x.a):
        raise ArithmeticError("incorrect root relation")
    return Dual(r, inverse((2*r) % P) @ x.d)


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1]


def add_scaled(a, b, scale):
    return [x+y*scale for x, y in zip(a, b)]


def matrix():
    # One specialization of fourteen algebraically free symbols. The values
    # live in a finite algebra, not in a physical scanner's parameter box.
    variables = []
    for j in range(DIM):
        a = Dual((j+2)*I)
        a.d[0, j] = 1
        variables.append(a)
    x, m, u = variables[0:2], variables[2:4], variables[4:6]
    g, d, g2, g3 = variables[10:]
    den = 1 + dot(u, u)
    c = dot(m, u)
    z = (c + root(c*c + den*(1-dot(m, m)), 0)) / den
    q = add_scaled(m, u, -z)
    p = add_scaled(x, q, (g-dot(u, x))/z)
    for j, (squared_index, length) in enumerate(((g2, g), (g3, d))):
        u = variables[6+2*j:8+2*j]
        h = root(squared_index-dot(q, q), 1+2*j)
        inc = h-dot(u, q)
        den = 1+dot(u, u)
        e = root(inc*inc - den*(squared_index-1), 2+2*j)
        z = h - (inc-e)/den
        x = add_scaled(p, q, (3+dot(u, p))/inc)
        q = add_scaled(q, u, h-z)
        p = add_scaled(x, q, (length-dot(u, x))/z)
    return np.vstack([y.d for y in p])


def minor(a):
    """Return independently indexed rows and their determinant."""
    rows = list(range(len(a)))
    det = 1
    for j in range(DIM):
        i = next((i for i in range(j, len(a)) if a[i, j]), None)
        if i is None:
            raise ArithmeticError(f"rank only {j}")
        rows[i], rows[j] = rows[j], rows[i]
        a[[i, j]] = a[[j, i]]
        det = det * int(a[j,j]) % P
        scale = pow(int(a[j,j]), -1, P)
        a[j+1:] = (a[j+1:] - (a[j+1:, j:j+1] * scale % P) * a[j]) % P
    return rows[:DIM], det


if __name__ == "__main__":
    selected, det = minor(matrix())
    if selected != list(range(DIM)) or det != 627:
        raise ArithmeticError("unexpected coefficient minor")
    print("Rows in minor order (from 0):", selected)
    print("Determinant modulo", P, "=", det)
