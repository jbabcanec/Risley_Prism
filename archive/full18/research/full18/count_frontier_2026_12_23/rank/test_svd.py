"""Independent arithmetic checks. Run python -B -S -m unittest test_svd."""
from fractions import Fraction as Q
from contextlib import redirect_stdout
import io
import random
import unittest

if __package__:
    from . import field_svd as f, spectral_collision as c
else:
    import field_svd as f, spectral_collision as c


class TestSingular(unittest.TestCase):
    def test_weighted_discriminant(self):
        # The centered covariance minus the lower estimate times I must be PSD.
        rng = random.Random(97203)
        for _ in range(100):
            n = rng.randint(1,100)
            p = [(rng.randrange(-200,200),rng.randrange(-100,100)) for i in range(n)]
            x0,y0 = [Q(sum(z),n) for z in zip(*p)]
            a = sum((x-x0)**2 for x,y in p)/n
            c0 = sum((y-y0)**2 for x,y in p)/n
            b = sum((x-x0)*(y-y0) for x,y in p)/n
            stats = f.moments(p)
            lo = stats['sigma2_squared_lower']
            self.assertEqual(stats['trace'],a+c0)
            self.assertGreaterEqual(min(a-lo,c0-lo,(a-lo)*(c0-lo)-b*b),0)
            self.assertLessEqual((a-lo)*(c0-lo)-b*b,Q(1,10**8))
            moved = [(10**12-y,x-10**10) for x,y in p[::-1]]
            self.assertEqual(stats,f.moments(moved))

    def test_shape_exclusion(self):
        p = [(-5,0),(0,5),(0,-5),(5,0),(0,0)]
        self.assertEqual(f.moments(p)['depth_lower'],2)
        self.assertEqual(f.exclude(p,1,'0.99999'),2)
        self.assertEqual(f.exclude(p,1,1),1)
        self.assertEqual(f.exclude([(0,0)]*4,1,0),1)

    def test_extent_exclusion(self):
        self.assertEqual(f.exclude([(-110,0),(110,0)],1,1),3)
        self.assertEqual(f.exclude([(-210,0),(210,0)],1,1),4)
        self.assertEqual(f.exclude([(-110,0),(110,0)],'0.01',1),1)

    def test_input(self):
        for p in ([], [(0.1,0)]):
            with self.assertRaises(ValueError):
                f.moments(p)
        for scale,e in [(0,1),(1,-1)]:
            with self.assertRaises(ValueError):
                f.exclude([(0,0)],scale,e)

    def test_archived_originals(self):
        out = io.StringIO()
        with redirect_stdout(out):
            f.audit()
        self.assertEqual((f.HERE/'field_svd.csv').read_text(encoding='utf-8'),out.getvalue())

    def test_exact_collision(self):
        with redirect_stdout(io.StringIO()):
            c.check()


if __name__ == '__main__':
    unittest.main()
