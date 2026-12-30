"""Exact diameter, threshold replay and an improved minimum-three example."""
from fractions import Fraction as F
from itertools import combinations_with_replacement
import random
import unittest

if __package__:
    from . import diameter,width
else:
    import diameter,width

class Tests(unittest.TestCase):
    def test_bound(self):
        w=width.check()
        self.assertGreater(w.l,F('189.212787320')*width.S)
        self.assertLess(w.h,F('189.212787322')*width.S)

    def test_farthest(self):
        rng=random.Random(20261223)
        for _ in range(250):
            cloud=[(F(rng.randrange(-5,6),rng.randrange(1,7)),rng.randrange(-2,3))
                   for _ in range(rng.randrange(1,38))]
            expected=max(diameter.dist2(a,b) for a,b in combinations_with_replacement(cloud,2))
            self.assertEqual(diameter.dist2(*diameter.farthest(cloud)),expected)

    def test_exclusion(self):
        points=[(0,0),(193,0),(15,46)]
        z=diameter.exclude(points,1)
        self.assertTrue(diameter.verify(points,1,z))
        self.assertFalse(diameter.verify(points,2,z))
        self.assertFalse(diameter.verify(points[1:],1,z))
        self.assertIsNone(diameter.exclude(points,2))
        self.assertEqual(diameter.exact_contact(points)['reason'],'nondiagonal')
        z['pair'][0][0]='-9'
        self.assertFalse(diameter.verify(points,1,z))

    def test_threshold(self):
        cloud=[(68,68),(-68,-68)]
        self.assertIsNone(diameter.exact_contact(cloud))
        cloud.append((60,0))
        self.assertEqual(diameter.exact_contact(cloud)['reason'],'alignment_and_opposition')
        self.assertIsNone(diameter.exact_contact(cloud+[(0,0)]))

    def test_three(self):
        from research.full18.window_inverse_2026_12_22 import extent,verify
        from research.full18.window_inverse_2026_12_22.test_verify import sample
        from research.full18.window_inverse_2026_12_22.test_extent_family import chart
        x=chart(3)
        x[12]=F(130)
        p=sample(x,F(1),800)
        e=F('0.7')
        proof=verify.certify(p,e,x,F(1))
        self.assertIsNotNone(proof)
        self.assertLessEqual(F(proof['upper_mm']),e)
        self.assertIsNone(extent.exclude(p,e,2))
        self.assertTrue(diameter.verify(p,e,diameter.exclude(p,e)))

if __name__=='__main__':
    unittest.main()
