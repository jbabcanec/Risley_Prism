"""Geometric exclusions, ordering and archived trace protocol."""
from copy import deepcopy
import csv
from fractions import Fraction as Q
import json
from pathlib import Path
import unittest

from research.full18.geometric_2026_12_22.repeat import (
    _later, _le, fits, reject, relaxed_fit, verify,
)


class RepeatTests(unittest.TestCase):
    def test_equal_sets_different_order(self):
        # Identical prefix/suffix point sets, opposed order around two spurs.
        a,b,o,u,v = (-2,0),(2,0),(0,0),(0,1),(0,-1)
        y = [a,o,u,v,o,b,(3,-5),(-3,-5),a,o,v,u,o,b]
        for metric in ("axis","euclidean"):
            cert = reject(y,".01",metric=metric)
            self.assertGreater(cert["cells"],0)
            self.assertTrue(verify(y,".01",cert,metric=metric))
            self.assertIsNone(relaxed_fit(y,".01",metric=metric))
            same = y[:8]+[a,o,u,v,o,b]
            self.assertIsNone(reject(same,0,metric=metric))
            self.assertIsNotNone(relaxed_fit(same,0,metric=metric))

    def test_dense_starts_and_orientation(self):
        # Repeated points on the return create fourteen candidate rows.
        # Every point of both spurs occurs on each visit in either order.
        a,b,o,u,v = (-2,0),(2,0),(0,0),(0,1),(0,-1)
        path = [a,o,u,v,o,b,(3,-5),(-3,-5)]+[a]*13
        wrong = path+[o,v,u,o,b]
        same = path+[o,u,v,o,b]
        for metric in ("axis","euclidean"):
            cert = reject(wrong,".01",metric=metric)
            self.assertGreater(cert["starts"],8)
            self.assertLessEqual(cert["cells"],2*(len(wrong)-1)**2)
            self.assertTrue(verify(wrong,".01",cert,metric=metric))
            for pts in (wrong,wrong[::-1]):
                self.assertFalse(fits(pts,".01",metric=metric))
                self.assertIsNone(relaxed_fit(pts,".01",metric=metric))
            for pts in (same,same[::-1]):
                self.assertTrue(fits(pts,0,metric=metric))
                self.assertIsNotNone(relaxed_fit(pts,0,metric=metric))

    def test_exact_repetition_and_pauses(self):
        period = [(0,0),(1,0),(1,1),(0,1)]
        for cycles in (1,2,4):
            for offset in range(4):
                path = period*cycles+period[:offset+1]
                path.insert(2,path[2])
                for metric in ("axis","euclidean"):
                    self.assertIsNone(reject(path,0,metric=metric))
                    self.assertIsNotNone(relaxed_fit(path,0,metric=metric))
        # Cuts in the interior of both wrapping segments.
        path = [(0,0),(1,0),(1,1),(-1,1),(-1,0),(".5",0)]
        self.assertIsNone(reject(path,0))
        self.assertIsNotNone(relaxed_fit(path,0))

    def test_threshold_metric_and_binding(self):
        y = [(0,0),(3,4)]
        # Same edge. For Euclidean error <5/4 the cut intervals are disjoint.
        threshold = Q(5,4)
        self.assertIsNone(reject(y,threshold))
        self.assertEqual(relaxed_fit(y,threshold)["condition"],"ordered_same_edge")
        eps = threshold-Q(1,10**35)
        cert = reject(y,eps)
        self.assertTrue(verify(y,eps,json.loads(json.dumps(cert))))
        self.assertIsNone(reject(y,eps,metric="axis"))
        self.assertFalse(verify(y,eps,cert,metric="axis"))
        self.assertFalse(verify(y,threshold,cert))
        self.assertFalse(verify(y[::-1],eps,cert))
        bad = deepcopy(cert)
        bad["starts"] = True
        self.assertFalse(verify(y,eps,bad))
        for metric in ("other",None):
            with self.assertRaises(ValueError):
                reject(y,0,metric=metric)
        for pts in ([],[(0,)],[(1,2,3)]):
            with self.assertRaises(ValueError):
                reject(pts,0)

    def test_same_edge_must_use_reachable_start(self):
        # Both cuts have to lie on the edge from -2 to 4. With e < 1.5
        # the prefix must end beyond 1 to match 4. A suffix starting
        # there cannot stay near the detour through -2. At exactly 1.5
        # both cuts can use 1, with a pause there until the detour ends.
        y = [(0,0),(-2,0),(4,0)]
        for pts in (y,y[::-1],y[:1]+[y[1]]+y[1:]):
            for metric in ("euclidean","axis"):
                threshold = Q(3,2)
                below = threshold-Q(1,10**35)
                for eps in (1,below):
                    cert = reject(pts,eps,metric=metric)
                    self.assertFalse(fits(pts,eps,metric=metric))
                    self.assertTrue(verify(pts,eps,cert,metric=metric))
                    self.assertIsNone(relaxed_fit(pts,eps,metric=metric))
                decision = relaxed_fit(pts,threshold,metric=metric)
                self.assertEqual(decision["condition"],"ordered_same_edge")
                self.assertTrue(fits(pts,threshold,metric=metric))
                self.assertIsNone(reject(pts,threshold,metric=metric))

    def test_nonintegral_same_edge_and_direction(self):
        # Euclidean threshold 3*sqrt(2)/2 along the diagonal. Exact
        # coordinate threshold 3/2. Reversing order preserves feasibility.
        y = [(0,0),(-2,-2),(4,4)]
        lo,hi = Q("2.1213203435596425"),Q("2.1213203435596426")
        self.assertLess(2*lo**2,9)
        self.assertGreater(2*hi**2,9)
        for pts in (y,y[::-1]):
            self.assertFalse(fits(pts,lo))
            self.assertTrue(fits(pts,hi))
            self.assertIsNotNone(reject(pts,lo))
            self.assertIsNone(relaxed_fit(pts,lo))
            self.assertIsNone(reject(pts,hi))
            self.assertEqual(relaxed_fit(pts,hi)["condition"],"ordered_same_edge")
            self.assertIsNotNone(relaxed_fit(pts,"1.5",metric="axis"))

    def test_integer_radical_comparison(self):
        cases = [(m,s*s) for m in range(-4,5) for s in range(6)]
        for a in cases:
            for b in cases:
                d = _later(a,b)
                self.assertEqual(d[0]-int(d[1]**.5),
                                 max(a[0]-int(a[1]**.5),b[0]-int(b[1]**.5)))
                self.assertEqual(_le(a,b),a[0]-int(a[1]**.5)<=b[0]+int(b[1]**.5))
        # Equality and its two neighbors for a large nonsquare radius.
        N = 10**100
        self.assertTrue(_le((2*N,N*N+1),(0,N*N)))
        self.assertFalse(_le((2*N,N*N-1),(0,N*N)))

    def test_untimed_archives(self):
        root = Path(__file__).resolve().parents[1]/"guarantee_2026_11_30"/"real_scans"
        for name,n,e,a in (("limacon_1_2",144,41264,29658),
                            ("trifolium_1_m2",144,29781,22556),
                            ("rose_1_m10",720,55197,39068),
                            ("rose_1_10",719,41665,32817)):
            with (root/("thorlabs_fig10_"+name+".csv")).open(encoding="utf-8-sig") as f:
                pts = [(r["x_mm"],r["y_mm"]) for r in csv.DictReader(f)][16:n]
            self.assertEqual(len(pts),n-16)
            for metric,v in (("euclidean",e),("axis",a)):
                lo,hi = Q(v,10**6),Q(v+1,10**6)
                for eps in (Q(1,100),lo):
                    c = reject(pts,eps,metric=metric)
                    self.assertFalse(fits(pts,eps,metric=metric))
                    self.assertTrue(verify(pts,eps,c,metric=metric))
                    self.assertIsNone(relaxed_fit(pts,eps,metric=metric))
                self.assertTrue(fits(pts,hi,metric=metric))
                self.assertIsNone(reject(pts,hi,metric=metric))
                self.assertIsNotNone(relaxed_fit(pts,hi,metric=metric))


if __name__=="__main__":
    unittest.main()
