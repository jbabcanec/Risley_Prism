"""Exact checks on abstract row fibers, independent of any scanner workpiece."""

from fractions import Fraction as Q
from io import StringIO
import unittest
from unittest.mock import patch

if __package__:
    from . import agreement as a
else:
    import agreement as a


def synthetic_graph(times, pairs, epsilon):
    """Two disjoint axis pairs on the unit circle, plus an empty fiber at 2."""
    builder = a.optics.Build()
    chart = {n: builder.var(n) for n in a.optics.NATIVE}
    for n in chart.keys() - {"v1", "v2"}:
        builder.atom("eq", chart[n], "zero_" + n)
    if times:
        builder.atom("gt", 1, "incident_axial")
    for i, t in enumerate(times):
        if t == 2:
            builder.atom("gt", 0, "empty")
        else:
            axis, other = ("v1", "v2") if t == 0 else ("v2", "v1")
            builder.atom("eq", chart[axis] * chart[axis] - 1, f"two_{i}")
            builder.atom("eq", chart[other], f"axis_{i}")
        for label in sorted(a.row_oracle.PHYSICAL_GUARDS - {"incident_axial"}):
            builder.atom("gt", 1, f"k{i}_" + label[3:])
    return a.optics.OpticalGraph(tuple(chart), tuple(builder.atoms), tuple(builder.labels),
                                a.optics.NATIVE, 20, ())


def query(writer, *args, **kwargs):
    stream = StringIO()
    writer(stream, *args, **kwargs)
    return stream.getvalue()


class AgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z3, _ = a.row_oracle.decision_backend._arithmetic()

    def check(self, source, expected, extra=()):
        solver = self.z3.Solver()
        solver.from_string(source)
        solver.add(*extra)
        self.assertEqual(solver.check(), expected)

    def test_variance_collapse_and_positive_variance_intersection(self):
        z3 = self.z3
        with patch.object(a.optics, "build_graph", side_effect=synthetic_graph):
            record = ([0,1], [(0,0)]*2, 0)
            shared = query(a.write_agreement, *record)
            self.assertEqual(shared.count("(declare-const"), 18)
            self.check(shared, z3.unsat)
            self.check(query(a.write_agreement, [0,0], [(0,0)]*2, 0), z3.sat)
            hull = query(a.write_agreement, *record, mode="hull")
            self.assertEqual(hull.count("__weight Real)"), 2*20)
            self.assertEqual(hull.count("(declare-const mean_"), 19)
            # Each row's mixture has two opposite unit vectors, equal
            # weights, the same zero mean and the same unit second moment.
            witness = []
            for i, axis in enumerate(("v1","v2")):
                for j in range(a.COPIES):
                    prefix = f"r{i}_c{j}__"
                    weight = z3.Q(1,2) if j<2 else 0
                    witness.extend([z3.Real(prefix+"weight") == weight,
                                    z3.Real(prefix+axis) == (1 if j==0 else -1)])
            self.check(hull, z3.sat, witness)
            self.check(hull, z3.unsat, [*witness, z3.Real("mean_norm2") != 1])

    def test_empty_row_and_empty_record(self):
        with patch.object(a.optics, "build_graph", side_effect=synthetic_graph):
            for mode in ("exact","hull"):
                self.check(query(a.write_agreement,[2],[(0,0)],0,mode=mode),self.z3.unsat)
                self.check(query(a.write_agreement,[],[],0,mode=mode),self.z3.sat)

    def test_one_ray_support_sign_and_sharp_equality(self):
        with patch.object(a.optics, "build_graph", side_effect=synthetic_graph):
            args = [0,1], [(0,0)]*2, 0
            valid = a.Cut(1, {"norm2":-1, "v1":3}, -1)
            source = query(a.write_support, *args, valid)
            self.assertEqual(source.count("(declare-const"),18)
            self.check(source,self.z3.unsat)
            self.check(query(a.write_support,*args,a.Cut(0,valid.direction,-1)),self.z3.sat)
            self.check(query(a.write_support,*args,a.Cut(1,valid.direction,"-1.00001")),self.z3.sat)

    def test_linear_secant_and_threshold(self):
        box = dict.fromkeys(a.OPTICS, (0,0)) | {"v1":(-1,1),"v2":(-2,2)}
        self.assertEqual(a.secant_error(box), 5)
        center_box = dict.fromkeys(a.OPTICS,(0,0)) | {"v1":(Q(-1,4),Q(1,4))}
        self.assertEqual(a.secant_error(center_box), Q(1,16))
        cuts = [a.Cut(0, {"norm2":-1}, -1)]
        self.check(query(a.write_outer,cuts,box=center_box),self.z3.unsat)
        self.check(query(a.write_outer,cuts,box=center_box,max_variance=Q(15,16)),self.z3.sat)
        point = dict.fromkeys(a.OPTICS,(0,0)) | {"v1":(Q(1,3),Q(1,3))}
        exact = query(a.write_outer, [], box=point)
        self.check(exact,self.z3.sat)
        self.check(exact,self.z3.unsat,[self.z3.Real("mean_norm2")!=self.z3.Q(1,9)])

    def test_validation_and_guard_binding(self):
        for cut in (a.Cut(0,{"fake":1},1), a.Cut(False,{},0), a.Cut(0,{"v1":0.3},0)):
            with self.assertRaises((ValueError,TypeError)):
                cut.potential()
        with self.assertRaises(ValueError):
            query(a.write_outer, [], box={"g":(0,1)})
        with self.assertRaises(ValueError):
            query(a.write_outer, [], box={"v1":(2,-2)})
        with self.assertRaises(ValueError):
            query(a.write_agreement, [], [], 0, mode="unknown")
        with patch.object(a.optics, "build_graph", side_effect=synthetic_graph):
            self.check(query(a.write_agreement,[0],[(0,0)],0,clearance=1),self.z3.sat)
            self.check(query(a.write_agreement,[0],[(0,0)],0,clearance=2),self.z3.unsat)

    def test_farkas_certificate_binding_and_replay(self):
        box = dict.fromkeys(a.OPTICS, (0,0)) | {"v1":(Q(-1,4),Q(1,4))}
        cuts = [a.Cut(0, {"norm2":-1}, -1)]
        proof = a.find_outer_conflict(cuts, box=box)
        self.assertTrue(a.verify_outer_conflict(cuts, proof, box=box))
        self.assertIn("cut_0",proof)
        self.assertFalse(a.verify_outer_conflict([], proof, box=box))
        self.assertFalse(a.verify_outer_conflict(cuts, proof | {"cut_0":"-1"}, box=box))
        self.assertFalse(a.verify_outer_conflict(cuts, proof, box=box, max_variance=1))
        self.assertIsNone(a.find_outer_conflict(cuts, box=box, max_variance=1))

    def test_workpiece_cell_binds_support_to_its_actual_row(self):
        cut = a.Cut(0, {"v2":1}, 0)
        box = {"v2":(1,1)}
        multipliers = a.find_outer_conflict([cut], box=box)
        with patch.object(a.optics, "build_graph", side_effect=synthetic_graph):
            record = ([0,1],[(0,0)]*2,0)
            graph = a.row_oracle.row_graph(*record,cut.row,cut.potential())
            proof = {"kind":a.row_oracle.nonexistence.DIRECT, "squares":[],
                     "multipliers":[[graph.labels.index("axis_0"),"-1"],
                                    [graph.labels.index("row_potential_negative"),"1"]]}
            proofs = {"cut_0":proof}
            self.assertTrue(a.verify_workpiece_cell(*record,[cut],multipliers,proofs,box=box))
            self.assertFalse(a.verify_workpiece_cell(*record,[cut],multipliers,{},box=box))
            self.assertFalse(a.verify_workpiece_cell(*record,[a.Cut(1,cut.direction,0)],
                                                     multipliers,proofs,box=box))


if __name__ == "__main__":
    unittest.main()
