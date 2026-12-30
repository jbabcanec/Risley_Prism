"""Structural checks for the prior-wide exclusion rules. No scan battery."""

from fractions import Fraction as Q
from itertools import product
from math import factorial, isqrt
import json
import unittest

if __package__:
    from . import exclude as rules
else:
    import exclude as rules

PREC = 10**60
ORDER = 24


def _box(r):
    a = PREC * Q(r)
    return a // 1, -((-a) // 1)


def _mul(a, b):
    terms = [x * y for x in a for y in b]
    return min(terms) // PREC, -(-max(terms) // PREC)


def _div(a, b):
    if b[0] <= 0:
        raise ArithmeticError("denominator sign")
    return (min(x * PREC // y for x in a for y in b),
            -min(-x * PREC // y for x in a for y in b))


def _sum(terms):
    lo = hi = 0
    for a, b in terms:
        lo += a
        hi += b
    return lo, hi


def _sub(a, b):
    return a[0] - b[1], a[1] - b[0]


class Jet:
    """Ordinary Taylor coefficients, outward-rounded at every operation."""

    def __init__(self, value):
        if isinstance(value, Jet):
            self.c = value.c
        elif isinstance(value, list):
            self.c = value
        else:
            self.c = [_box(value)] + [(0, 0)] * ORDER

    def __add__(self, other):
        return Jet([_sum(pair) for pair in zip(self.c, Jet(other).c)])

    __radd__ = __add__

    def __sub__(self, other):
        return Jet([_sub(a, b) for a, b in zip(self.c, Jet(other).c)])

    def __rsub__(self, other):
        return Jet(other) - self

    def __mul__(self, other):
        b = Jet(other).c
        return Jet([_sum(_mul(self.c[j], b[i-j]) for j in range(i+1))
                    for i in range(ORDER+1)])

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = Jet(other).c
        out = []
        for i, a in enumerate(self.c):
            rest = _sum(_mul(out[j], b[i-j]) for j in range(i))
            out.append(_div(_sub(a, rest), b[0]))
        return Jet(out)

    def __rtruediv__(self, other):
        return Jet(other) / self

    def root(self):
        a, b = self.c[0]
        if a <= 0:
            raise ArithmeticError("square root sign")
        out = [(isqrt(PREC*a), isqrt(PREC*b)+1)]
        twice = _sum((out[0], out[0]))
        for i in range(1, ORDER+1):
            rest = _sum(_mul(out[j], out[i-j]) for j in range(1, i))
            out.append(_div(_sub(self.c[i], rest), twice))
        return Jet(out)


def _majorant(sign):
    # Equation (3) in positive_majorant_2026_12_13. The base values
    # certify convergence in a neighborhood by strict inequalities.
    U, N, q0, offset = Q(".325"), Q("1.55"), Q(".05"), Q("7.08")
    p = r = Jet(q0)
    x = y = offset + 6 * p / (1-p*r).root()
    for sigma, length in zip(sign, (15, 15, 200)):
        u, v = (Jet([_box(U * s**i / factorial(i)) for i in range(ORDER+1)])
                for s in (sigma, -sigma))
        a, c = p*r, (v*p + u*r)/2
        h = (N*N-a).root()
        inc = h-c
        disc = inc*inc - (1+U*U)*(N*N-1)
        k = (N*N-1)/(inc + disc.root())
        if min(inc.c[0][0], (h-k).c[0][0]) <= 0:
            raise ArithmeticError("branch")
        pp, rr = p+k*u, r+k*v
        z, base = (1-pp*rr).root(), (1-a).root()
        px, py = x+3*p/base, y+3*r/base
        t = (v*px+u*py)*k/(2*z*(1-c/base))
        x, y = px+length*pp/z+t*(u+p/base), py+length*rr/z+t*(v+r/base)
        p, r = pp, rr
    return x.c


def derive():
    table = [_majorant((1, a, b)) for a, b in product((-1, 1), repeat=2)]
    # Supremum of even moments occurs at a corner. Opposite corners
    # have identical even moments. Cauchy bounds intermediate orders.
    moments = {j: Q(max(row[j][1] for row in table)*factorial(j), PREC)
               for j in range(0, ORDER+1, 2)}
    constants = []
    for j in range(ORDER+1):
        if j % 2:
            square = moments[j-1] * moments[j+1]
        else:
            square = moments[j]**2
        constants.append(isqrt((square*22**(2*j)) // 1) + 1)
    return tuple(constants)


def check(points, eps=0, deadline=None, ordered=True, times=None, prior="december"):
    args = (tuple((Q(x),Q(y)) for x,y in points), Q(eps),
            None if deadline is None else Q(deadline), ordered,
            None if times is None else tuple(map(Q,times)), prior)
    result = rules.exclusion(*args)
    if result is not None:
        if json.loads(json.dumps(result)) != rules.exclusion(*args):
            raise AssertionError("non-replayable evidence")
    return result


class ExclusionTests(unittest.TestCase):
    def test_moment_certificates(self):
        self.assertEqual(derive(), rules.DERIVATIVE)

    def test_physical_bounds(self):
        # This also checks the interpolation used for n in [1,1.55].
        U, N, q0 = Q(".325"), Q("1.55"), Q(".05")
        self.assertLess(5*(1-U**2)**2,4)
        small = Q(22,7*90)
        self.assertLess(2*(small/(1-small**2/2))**2, q0**2)
        self.assertLess(50,Q("7.08")**2)
        Qs = (q0, Q(".238"), Q(".445"), Q(".6935"))
        Zs = tuple(map(Q, (".998",".971",".895",".720")))
        Ks = tuple(map(Q, ("1.051","1.157","1.390")))
        for q,z in zip(Qs,Zs):
            self.assertLess(q*q+z*z,1)
        for i,(q,z,k) in enumerate(zip(Qs,Zs,Ks)):
            for n in (1,N):
                rhs = U*q+(n+1+(1+U*U)*k*k*(n-1))/(2*k)
                self.assertGreater(n*n-q*q,rhs*rhs)
            self.assertLess(q+U*k*(N-1),Qs[i+1])
            self.assertGreater(z,k*(N-1))
        self.assertLess(Q("7.08")+6*q0/Zs[0],Q("7.4"))
        lengths = (18,18,203)
        reach = sum(h*q/z for h,q,z in zip(lengths,Qs[1:],Zs[1:]))
        spread = sum(h*((2*q-q0)/z-q0/N) for h,q,z in zip(lengths,Qs[1:],Zs[1:]))
        self.assertLess(reach+Q("7.4"),217)
        self.assertLess(spread,395)
        theta = Q(22,7)*Q(25,180)
        self.assertLess(2*(theta/(1-theta**2/2))**2,Q(3,4)**2)
        old = tuple(map(Q, (".8",".2",".013",".000056")))
        for z,zn in zip(old,old[1:]):
            self.assertGreaterEqual(z*z,zn*zn+3*zn)
        self.assertLess(12+sum(h/z for h,z in zip(lengths,old[1:])),4000000)

    def test_exact_ties_and_clock_contract(self):
        for prior in ("december","october"):
            self.assertIsNone(check([(0,0),(2,0)],1,times=[-2,-2],prior=prior))
            self.assertEqual(check([(0,0),(2,0)],1-Q(1,10**30),times=[-2,-2],
                                   prior=prior)["name"],"simultaneous")
            self.assertEqual(check([(0,0)]*2,deadline=0,prior=prior)["kind"],"zero_deadline")
            self.assertIsNone(check([(0,0)]*2,times=[0,0],deadline=0,prior=prior))

    def test_screen_and_shared_center(self):
        self.assertEqual(check([(200,100)])["kind"],"radius")
        self.assertEqual(check([(-200,0),(200,0)])["kind"],"spread")
        self.assertIsNone(check([(-200,0),(200,0)],3))
        self.assertIsNone(check([(-200,0),(200,0)],prior="october"))
        self.assertEqual(check([(4000001,0)],prior="october")["kind"],"radius")

    def test_uniform_and_irregular_across_unsorted_times(self):
        row = [(0,0),(0,0),(1,0)]
        for middle,kind in [(".001","finite_difference"),(".0009","divided_difference")]:
            times = [".002",0,middle]
            result = check(row,times=times)
            self.assertEqual((result["kind"],result["order"],result["rows"]),(kind,2,[1,2,0]))
            self.assertIsNone(check(row,".5",times=times))
            self.assertIsNone(check(row,times=times,prior="october"))
        # All coordinates separately pass the first derivative bound.
        self.assertEqual(check([(0,0),(6,6)],times=[0,".001"])["order"],1)
        self.assertIsNone(check([(0,0),(7747,0)],times=[0,1],eps=7747))
        self.assertIsNone(check([(0,0),("7.747",0)],times=[0,".001"]))

    def test_newton_high_order(self):
        # For this cubic-order finite difference, every two- and
        # three-point *consecutive* lower-order check passes.
        p = [(i%2,0) for i in range(4)]
        self.assertEqual(check(p,times=[0,".003",".006",".009"])["order"],3)
        self.assertEqual(check(p,times=[0,".003",".006",".0091"])["order"],3)

    def test_free_deadline(self):
        self.assertEqual(check([(0,0),(1,0)],deadline=".0001")["kind"], "flight")
        self.assertEqual(check([(0,0),(1,0),(0,0)],deadline=".001")["kind"],"ordered_duration")
        # A near reversal is allowed much more time than its displacement
        # alone demands. The second-order chord estimate is direction-free.
        self.assertIsNone(check([(0,0),(1,0),(0,0)],deadline=".1"))
        p = [(i,j) for i in range(10) for j in range(10)]
        self.assertEqual(check(p,deadline=".004",ordered=False)["kind"],"packing")
        self.assertIsNone(check(p,deadline=".004",ordered=False,eps=5))

    def test_stationary_shared_witness(self):
        # Flat wedges, centered axial beam, arbitrary times and order.
        e = Q(1,10**25)
        p = [(e,-e),(-e,e),(0,0),(e,e)]*9
        for prior in ("october","december"):
            self.assertIsNone(check(p,e,deadline=e,prior=prior))
            self.assertIsNone(check(p,e,deadline=e,ordered=False,prior=prior))
            self.assertIsNone(check(p,e,times=[i*e for i in range(len(p))],prior=prior))
            self.assertIsNone(check(p,e,times=[e*i*i for i in range(len(p))],prior=prior))


if __name__ == "__main__":
    unittest.main()
