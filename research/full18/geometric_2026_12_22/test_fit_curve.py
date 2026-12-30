"""Curve proposals and verification on archived ordered records."""
import csv
from pathlib import Path
import unittest

try:
    import numpy as np
    import scipy
except ImportError as err:
    raise unittest.SkipTest("requires NumPy and SciPy") from err

from research.full18.geometric_2026_12_22.fit_curve import fit, fit_axes, sampled_error
from research.full18.geometric_2026_12_22.pathproof import certify


def _records():
    root = Path(__file__).resolve().parents[1]/"guarantee_2026_11_30"/"real_scans"
    for label,n,ratio in (("limacon_1_2",144,2),("trifolium_1_m2",144,-2),
                          ("rose_1_m10",720,-10),("rose_1_10",719,10)):
        with (root/("thorlabs_fig10_"+label+".csv")).open(encoding="utf-8-sig") as f:
            pts = [(row["x_mm"],row["y_mm"]) for row in csv.DictReader(f)][16:n]
        yield pts,ratio


class CurveFitTests(unittest.TestCase):
    def check(self,points,x,t,ratio):
        self.assertEqual(x.shape,(18,))
        self.assertEqual(t.shape,(len(points),))
        self.assertEqual(t[0],0.)
        self.assertTrue((np.diff(t)>0).all())
        self.assertLessEqual(np.max(abs(x[:3])),3.5)
        self.assertEqual(x[1],ratio*x[0])
        self.assertTrue(float(x[2]/x[0]).is_integer())

    def test_two_active_coordinate_norm(self):
        for points,ratio in _records():
            with self.subTest(ratio=ratio):
                x,t = fit_axes(points)
                self.check(points,x,t,ratio)
                self.assertEqual(x[5],0.)
                self.assertLess(sampled_error(x,t,points,axes=True),.1)
                proof = certify(x,t,points,".1",metric="axis")
                self.assertIsNotNone(proof)

    def test_three_active_euclidean(self):
        for points,ratio in _records():
            with self.subTest(ratio=ratio):
                x,t = fit(points)
                self.check(points,x,t,ratio)
                self.assertLess(sampled_error(x,t,points),.1)
                proof = certify(x,t,points,".1",metric="euclidean")
                self.assertIsNotNone(proof)

    def test_synthetic_ratio_and_progress(self):
        angle = np.linspace(0.,2.5*np.pi,180)
        z = .35-.45j+1.5*np.exp(1j*angle)+.82*np.exp(-3j*angle)
        y = np.column_stack([z.real,z.imag])
        x,t = fit(y,ratio=-3,third=False)
        self.check(y,x,t,-3)
        self.assertEqual(x[5],0.)
        self.assertLess(sampled_error(x,t,y),.05)
        x,t = fit_axes(y,ratio=-3,relax_ratio=True)
        self.assertLess(abs(x[1]/x[0]+3),.05)
        self.assertTrue((np.diff(t)>0).all())
        self.assertLess(sampled_error(x,t,y,axes=True),.05)

    def test_invalid_input(self):
        for f in (fit,fit_axes):
            for rows in ([],[[0.,0.]],[[1.,2.]]*9,[[1.,np.inf]]*12):
                with self.assertRaises(ValueError):
                    f(rows)
            with self.assertRaises(ValueError):
                f(next(_records())[0],ratio=1)


if __name__=="__main__":
    unittest.main()
