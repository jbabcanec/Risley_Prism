"""Structural checks of the binary timestamp reduction, no numerical fitting."""
from fractions import Fraction as Q
from itertools import combinations
import unittest

if __package__:
    from . import graph
else:
    import graph

if __package__ and "." in __package__:
    from ..engine.proof import witness
else:
    from engine.proof import witness


class TestGraph(unittest.TestCase):
    def test_uniform_inequalities(self):
        bounds = graph.verify_constants()
        self.assertLess(bounds["screen_error"],Q("3e-9"))
        self.assertEqual(bounds["ideal_drop"],Q(".0024375"))
        self.assertLess(bounds["maximum_collision_drop"],Q(".0002"))

    def test_all_color_pairs_and_phase_tails(self):
        # The worst tail is uniformly bounded regardless of suffix length.
        colors = tuple(range(64))+(63,)*4
        speeds = graph.scanner(colors)[:3]
        labels = graph.induced_coloring(len(colors),speeds)
        self.assertTrue(all(v*graph.B**len(colors)%1==0 for v in speeds))
        for i,k in enumerate(colors):
            for j,v in enumerate(speeds):
                a = (v*graph.B**i)%1
                tail = a-Q((k//4**j)%4,4)
                self.assertGreaterEqual(tail,0)
                self.assertLess(tail,Q(1,graph.B))
        for i,j in combinations(range(64),2):
            self.assertNotEqual(labels[i],labels[j])
            dt = graph.B**j-graph.B**i
            self.assertGreater(max(abs(v*dt-round(v*dt)) for v in speeds),
                               Q(1,4)-Q(1,graph.B))

    def test_exact_signed_schedule_and_strict_replay(self):
        # The largest integer is above binary64 range. Both signs and
        # both anchor rows pass through the same exact interval replay.
        colors = tuple(range(64))*3
        n = len(colors)
        edges = [(i,i+1) for i in range(n-1)]+[(0,n-1),(0,16),(23,180)]
        p,proof = graph.coloring_witness(n,edges,colors)
        center = graph.B**n
        self.assertEqual(len(p.points),2+2*len(edges))
        self.assertEqual(sorted(set(p.times)),list(p.times))
        self.assertEqual(p.times[0],0)
        self.assertGreater(center.bit_length(),1024)
        self.assertEqual(set(p.times),{0,center}|{
            center+sign*(graph.B**j-graph.B**i)
            for i,j in edges for sign in (-1,1)})
        self.assertEqual(tuple(map(Q,proof["timestamps"])),p.times)
        self.assertLess(Q(proof["max_error_upper_mm"]),graph.YES)
        self.assertEqual(proof["kind"],"scanner")
        self.assertEqual(graph.build_problem(n,edges).epsilon,graph.EPS)

    def test_collision_rejects_this_scanner_at_large_tolerance(self):
        # This only rejects the supplied chart. It does not classify the graph.
        x = graph.scanner([0,0])
        labels = graph.induced_coloring(2,x[:3])
        self.assertEqual(labels[0],labels[1])
        p = graph.build_problem(2,[(0,1)],graph.NO)
        self.assertIsNone(witness(p,x,p.times,96))

    def test_validation_and_undirected_edges(self):
        p = graph.build_problem(2,[(1,0),(0,1)])
        self.assertEqual(p,graph.build_problem(2,[(0,1)]))
        for bad in [[(0,0)],[(0,2)],[(-1,0)]]:
            with self.assertRaises(ValueError):
                graph.build_problem(2,bad)
        for bad in [[1,1],[1],[1,64],[-1,1]]:
            with self.assertRaises(ValueError):
                graph.coloring_witness(2,[(0,1)],bad)


if __name__=="__main__":
    unittest.main()
