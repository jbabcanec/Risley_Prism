"""Exact arithmetic for the Taylor-limit fold at nine arbitrary times.

No scan inputs. Run with Python 3.10 or later, standard library only.
See fold.md for definitions, column order and the argument lifting from F_p.
"""
from fractions import Fraction as Q

from check_rank_bridge import determinant_mod


def require(condition):
    if not condition:
        raise ArithmeticError("fold certificate failed")


class Jet:
    """Rational Taylor coefficients through degree two along one line."""

    def __init__(self, a, b=0, c=0):
        self.a, self.b, self.c = Q(a), Q(b), Q(c)

    @staticmethod
    def of(x):
        return x if isinstance(x, Jet) else Jet(x)

    def __neg__(self):
        return Jet(-self.a, -self.b, -self.c)

    def __add__(self, other):
        x = self.of(other)
        return Jet(self.a + x.a, self.b + x.b, self.c + x.c)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self.of(other))

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        x = self.of(other)
        return Jet(self.a*x.a, self.a*x.b+self.b*x.a,
                   self.a*x.c+self.b*x.b+self.c*x.a)

    __rmul__ = __mul__

    def __rtruediv__(self, other):
        a, b, c = self.a, self.b, self.c
        return self.of(other) * Jet(1/a, -b/a**2, b**2/a**3-c/a**2)


def coefficients(t, direction):
    """C(x + h direction), at e=(t,0), modulo h^3."""
    values = [Q(4, 3), Q(7, 5), Q(3, 2), 6, 100, t, 0]
    point = [Jet(a, b) for a, b in zip(values, direction)]
    n, g, d = point[:3], point[3], point[4]
    levers = [d+(2-j)*g+sum(3/x for x in n[j+1:]) for j in range(3)]
    out = []
    for j in range(3):
        for i in range(j+1):
            factor = n[j]-1 if i == j else n[j]
            out.append(1 / (factor*levers[i]*levers[j]))
    out += [(1 / (n[j]*levers[j]))*e for e in point[5:] for j in range(3)]
    return out


def rows():
    """Rows of [V,W], coefficient degrees 0 to 8 for x then y."""
    speeds = (1, 5, 25)
    offsets = (Q(1, 10), Q(2, 10), Q(3, 10))
    cos, sin = [[Q(1)]*3], [[Q(0)]*3]
    for k in range(1, 9):
        a, b = cos[-1], sin[-1]
        cos.append([-s*v/k for s, v in zip(speeds, b)])
        sin.append([s*u/k for s, u in zip(speeds, a)])
    x = [[a-b*t for a, b, t in zip(u, v, offsets)] for u, v in zip(cos, sin)]
    y = [[b+a*t for a, b, t in zip(u, v, offsets)] for u, v in zip(cos, sin)]
    result = []
    for axis in (0, 1):
        for k in range(9):
            v = [int(k == 0 and i == axis) for i in range(2)]
            v += (sin[k] if axis else cos[k])
            v += (cos[k] if axis else [-u for u in sin[k]])
            v += (x[k-1] if axis else [-u for u in y[k-1]]) if k else [0]*3
            p = y if axis else x
            w = [-sum(p[r][i]*x[k-r][j] for r in range(k+1))
                 for j in range(3) for i in range(j+1)]
            w += [-int(axis == a)*u for a in range(2) for u in x[k]]
            result.append((v, w))
    return result


def dot(a, b):
    require(len(a) == len(b))
    return sum(x*y for x, y in zip(a, b))


def jacobian(vw, t):
    columns = []
    for i in range(7):
        direction = [int(i == j) for j in range(7)]
        columns.append([z.b for z in coefficients(t, direction)])
    return [v + [dot(w, c) for c in columns] for v, w in vw]


def determinant(matrix):
    """Rational Gaussian elimination, including row signs."""
    a = [[Q(v) for v in row] for row in matrix]
    det = Q(1)
    for j in range(len(a)):
        i = next((i for i in range(j, len(a)) if a[i][j]), None)
        if i is None:
            return Q(0)
        if i != j:
            a[i], a[j] = a[j], a[i]
            det = -det
        det *= a[j][j]
        for i in range(j+1, len(a)):
            factor = a[i][j] / a[j][j]
            a[i] = [x-factor*y for x, y in zip(a[i], a[j])]
    return det


PRIME = 1019


def reduce_mod(z):
    return z.numerator*pow(z.denominator, -1, PRIME) % PRIME


def cofactor(matrix, i, j):
    minor = [row[:j]+row[j+1:] for k, row in enumerate(matrix) if k != i]
    return (-1)**(i+j)*determinant_mod(minor, PRIME) % PRIME


def transverse(vw, t):
    jac = jacobian(vw, t)
    require(determinant_mod(jac, PRIME) == 0)
    # Zero-based column 8 and row 16 of the adjugate.
    right = [cofactor(jac, 8, j) for j in range(18)]
    left = [cofactor(jac, i, 16) for i in range(18)]
    require(all(reduce_mod(dot(row, right)) == 0 for row in jac))
    require(all(reduce_mod(dot(list(col), left)) == 0 for col in zip(*jac)))
    second = [2*z.c for z in coefficients(t, right[11:])]
    return reduce_mod(dot(left, [dot(w, second) for _, w in vw]))


if __name__ == "__main__":
    vw = rows()
    c, pos, neg = [determinant(jacobian(vw, t)) for t in (0, 1, -1)]
    a, b = (pos+neg)/2-c, (pos-neg)/2
    require(a != 0 and reduce_mod(a) != 0)
    require(-Q(189, 1000) < b/a < -Q(188, 1000))
    require(Q(37, 10000) < c/a < Q(38, 10000))
    require(b*b-4*a*c > 0)
    print("Monic determinant has two positive simple roots")
    print("D(t) modulo 1019, high to low:", tuple(map(reduce_mod, (a, b, c))))
    require(tuple(map(reduce_mod, (a, b, c))) == (902, 638, 639))
    for t, expected in ((250, 229), (818, 469)):
        require(reduce_mod(a*t*t+b*t+c) == 0)
        value = transverse(vw, t)
        print(f"Transversality at {t} modulo 1019 =", value)
        require(value == expected and value != 0)

