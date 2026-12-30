"""Check the CAD height comparator and its binding to the actual optical graph."""

from dataclasses import replace
from fractions import Fraction as Q
from math import factorial
import unittest
from unittest.mock import patch

if __package__:
    from . import clearance as c
else:
    import clearance as c


class ClearanceTests(unittest.TestCase):
    def test_saturating_arithmetic(self):
        for cap in (0,1,2,7,32,377):
            for x in (0,1,2,5,100,1000):
                for y in (0,1,2,4,11):
                    self.assertEqual(c._multiply(x,y,cap),min(cap+1,x*y))
                    self.assertEqual(c._power(x,y,cap),min(cap+1,x**y))

    def test_height_recurrence_on_both_sides_of_exact_bound(self):
        for d,h,n in ((1,2,0),(1,2,1),(2,5,1),(1,1,2),(2,3,2)):
            height,degree = h,d
            for _ in range(n):
                k = 4*degree
                height = factorial(k)*(2*degree*height**2)**k
                degree = 8*degree**2
            self.assertFalse(c._height_fits(d,h,n,height-1))
            self.assertTrue(c._height_fits(d,h,n,height))
            self.assertTrue(c._height_fits(d,h,n,2*height))

    def test_clearance_comparison_for_a_small_mock_format(self):
        # Isolate the exact rational comparison; the real graph has many
        # more variables, making a positive authorized floor impractical.
        with (
            patch.object(c.optics,"NATIVE",()),
            patch.object(c.optics,"build_graph",return_value=None),
            patch.object(c,"_format",return_value=(1,2,0)),
        ):
            self.assertTrue(c.authorized_clearance([],[],0,Q(1,6)))
            self.assertTrue(c.authorized_clearance([],[],0,Q(1,7)))
            self.assertFalse(c.authorized_clearance([],[],0,Q(2,11)))

    def test_graph_format_tracks_clock_selection_and_duplicate_rays(self):
        t = (Q(0), Q(1,60), Q(1,60))
        g = c.optics.build_graph(t,((1,2),)*3,0)
        degree,height,count = c._format(g,[0,1])
        self.assertEqual(degree,2)
        self.assertEqual(count,len(g.variables))
        self.assertGreater(count,len(c.optics.NATIVE))
        self.assertTrue(any("_principal_" in label for label in g.labels))
        with self.assertRaises(ValueError):
            c._format(g,[0,1,2])
        # Subtracting the slack from a rational-valued physical guard adds
        # the coefficient denominator AFTER integer normalization.
        index = g.labels.index("k1_j3_air_forward")
        atoms = list(g.atoms)
        denominator = height+123
        atoms[index] = ("gt",{(("testguard",1),):Q(1,denominator)})
        self.assertEqual(c._format(replace(g,atoms=tuple(atoms)),[0,1])[1],denominator+1)
        labels = list(g.labels)
        labels[index] = "changed_guard"
        with self.assertRaises(ValueError):
            c._format(replace(g,labels=tuple(labels)),[0,1])

    def test_actual_floor_rejection_saturates_before_graph_construction(self):
        with patch.object(c.optics,"build_graph",side_effect=AssertionError("unneeded graph build")):
            self.assertTrue(c.authorized_clearance([0],[(0,0)],0,0))
            for floor in (Q(-1),Q(2),Q(1,10),Q(1,2**16384)):
                self.assertFalse(c.authorized_clearance([0],[(0,0)],0,floor))
        with self.assertRaises(ValueError):
            c.authorized_clearance([0],[],0,0)
        with self.assertRaises(TypeError):
            c.authorized_clearance([0],[(0,0)],0,0.1)


if __name__=="__main__":
    unittest.main()
