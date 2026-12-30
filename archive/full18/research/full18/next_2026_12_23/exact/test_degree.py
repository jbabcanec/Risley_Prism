"""Cross-check modular branches with the unsimplified scalar kick formula."""

from itertools import product
import unittest

from . import degree as m


def direct(a, l, z, H, r, n):
    """Use k=(n²-1)/(I+S) throughout, independent of the reduced quotient."""
    p = m.P
    T = 6*m.inv(z) % p
    I = (H-r*a) % p
    U = (3+r*(l+T*a))*m.inv(I) % p
    for S in m.roots(I*I-(1+r*r)*(n*n-1)):
        k = (n*n-1)*m.inv(I+S) % p
        q = (a+r*k) % p
        V = (18-H*U)*m.inv(H-k) % p
        for h in m.roots(n*n-q*q):
            i = (h-r*q) % p
            Y = (3+r*(l+(T+U)*a+V*q))*m.inv(i) % p
            for x, y in m.extension_roots(i*i-(1+r*r)*(n*n-1)):
                c = (n*n-1)*m.inv((i+x)**2-19*y*y) % p
                # Second kick factor k2 and air slope (q+r*k2)/(h-k2).
                u, v = c*(i+x) % p, -c*y % p
                norm_inv = m.inv((h-u)**2-19*v*v)
                re = ((q+r*u)*(h-u)+19*r*v*v)*norm_inv % p
                im = ((q+r*u)*v+r*v*(h-u))*norm_inv % p
                yield (((T+U)*a+(V+Y)*q+(221-h*Y)*re) % p, (221-h*Y)*im % p)


class DegreeChecks(unittest.TestCase):
    def test_all_signed_spots_against_direct_propagation(self):
        t, r, n, lam = m.base(m.P, 235863)
        for d, w, z, sign in product(m.roots(lam), m.roots(2),
                                      m.roots(m.inv(1+2*t*t)), (-1, 1)):
            args = (sign*w*t*z % m.P, -5*sign*w % m.P, z, d*z % m.P, r, n)
            self.assertEqual(list(direct(*args)), list(m.signed_spots(*args)))

    def test_four_distinct_roots(self):
        a, b = m.certify().values()
        self.assertNotIn(0, a | b)
        self.assertEqual(len(a | b), 40)


if __name__ == '__main__':
    unittest.main()
