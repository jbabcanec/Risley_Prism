"""Check support loss independently on every linear piece, including ties."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import isqrt
import unittest

from .envelope import compression, L, M
from .problem import Problem


class EnvelopeTests(unittest.TestCase):
    def check(self,p,delta):
        delta = Q(delta)
        keep = compression(p,delta)
        self.assertEqual(keep,tuple(sorted(set(keep))))
        self.assertTrue(keep and 0 <= keep[0] and keep[-1] < len(p.points))
        times = p.slots
        t = [v-min(times) for v in times]
        span = max(t)
        lo,hi = Q(-L),L+M*span
        if delta:
            cells = span*(hi-lo)/delta
            q = max(1,isqrt(cells//1))
            if q*q < cells:
                q += 1
            self.assertLessEqual(len(keep),4*(2*q-1))

        for axis,sign in product(range(2),(-1,1)):
            y = [sign*z[axis]+M*x*x/2 for x,z in zip(t,p.points)]
            # The difference of the two upper envelopes is affine on each
            # interval between pair crossings. Its maximum is at an endpoint.
            knots = {lo,hi}
            for i,j in combinations(range(len(t)),2):
                if t[i] != t[j]:
                    slope = (y[i]-y[j])/(t[i]-t[j])
                    if lo <= slope <= hi:
                        knots.add(slope)
            for a in knots:
                values = [a*x-b for x,b in zip(t,y)]
                self.assertLessEqual(max(values)-max(values[i] for i in keep),delta)
        return keep

    def test_extrema_at_equal_times(self):
        points = [(-1,0),(0,1),(1,0),(0,-1),(0,0),(-1,0)]
        p = Problem(points,0,times=[-2]*len(points))
        self.assertEqual(self.check(p,0),(0,1,2,3))
        self.assertEqual(self.check(p,Q(1,100)),(0,1,2,3))
        self.assertEqual(compression(Problem([],0,times=[])),())

    def test_support_on_short_rational_words(self):
        times = [Q(j,10000) for j in (4,-1,1,3,-1)]
        for signs in product((-1,0,1),repeat=4):
            points = list(zip(signs,reversed(signs)))+[(1,-1)]
            p = Problem(points,0,times=times)
            self.check(p,0)
            self.check(p,Q(2))

    def test_clipped_domain_and_breaks(self):
        # Create a chain whose successive crossing slopes are prescribed.
        # Ties at a domain end, zero-length pieces and out-of-domain lines.
        span = Q(1,100)
        slopes = [-L-1,-L,0,0,Q(1,2),Q(1),L+M*span,L+M*span+1]
        times = [span*i/len(slopes) for i in range(len(slopes)+1)]
        b = [Q(0)]
        for a,v,w in zip(slopes,times,times[1:]):
            b.append(b[-1]+a*(w-v))
        points = [(v-M*x*x/2,0) for x,v in zip(times,b)]
        p = Problem(points,0,times=times)
        for d in (0,Q(1,20),Q(100),Q(10**8)):
            self.check(p,d)

    def test_empty_bins_and_exact_thinning(self):
        n = 17
        points = [(0,0)]*n
        p = Problem(points,0,ticks=[i*i for i in range(n)],deadline=Q(1,1000))
        self.assertEqual(self.check(p,0),tuple(range(n)))
        self.assertEqual(self.check(p,Q(1,10**100)),tuple(range(n)))
        self.assertLess(len(self.check(p,2)),n)
        self.assertEqual(len(self.check(p,1000)),1)
        # Keep normalized timestamps when retaining a subset of a grid.
        translated = Problem(points,0,times=[x-Q(10**15,7) for x in p.slots])
        self.assertEqual(compression(p,2),compression(translated,2))

    def test_restrictions(self):
        for kw in ({},{"mode":"grid","ordered":False},{"prior":"october","times":[0]}):
            with self.assertRaises(ValueError):
                compression(Problem([(0,0)],0,**kw))
        with self.assertRaises(ValueError):
            compression(Problem([(0,0)],0,times=[0]),-1)


if __name__ == "__main__":
    unittest.main()
