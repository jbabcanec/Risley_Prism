"""Structural and proof-replay regression checks for the one-row oracle."""

from copy import deepcopy
from fractions import Fraction as Q
from itertools import islice
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import row_oracle as row
else:
    import row_oracle as row


TIMES = (Q(13, 20), Q(-1, 60))
PAIRS = ((4, 2), (Q(2, 3), -1))
EPS = Q(2, 5)
D_MINUS_50 = {(("d", 1),): Q(1), (): Q(-50)}


class RowChecks(unittest.TestCase):
    def test_row_graph_is_the_measured_row_plus_one_strict_atom(self):
        raw = row.optical_graph.build_graph(TIMES[1:], PAIRS[1:], EPS)
        terms = {(("bx", 1), ("v3", 2)): "2/3", (("tx", 3),): -2}
        graph = row.row_graph(TIMES, PAIRS, EPS, 1, terms)
        self.assertEqual(graph.denominator, 60)
        self.assertEqual((graph.variables, graph.outputs, graph.native),
                         (raw.variables, raw.outputs, raw.native))
        self.assertEqual(graph.labels[:-1], raw.labels)
        self.assertEqual(graph.atoms[:-1], raw.atoms)
        self.assertEqual(graph.atoms[-1], ("gt", {(("bx", 1), ("v3", 2)): Q(-2, 3),
                                                  (("tx", 3),): Q(2)}))

    def test_positive_clearance_changes_only_the_19_physical_guards(self):
        old = row.row_graph(TIMES, PAIRS, EPS, 1, {})
        floor = Q(1, 11)
        new = row.row_graph(TIMES, PAIRS, EPS, 1, {}, floor)
        changed = set()
        for label, before, after in zip(old.labels, old.atoms, new.atoms, strict=True):
            if before != after:
                changed.add(label)
                self.assertEqual(before[0], "gt")
                self.assertEqual(after, ("ge", row.optical_graph.Expr(before[1]) - floor))
        self.assertEqual(changed, row.PHYSICAL_GUARDS)
        self.assertEqual(len(changed), 19)
        self.assertTrue(any(row._clock_branch(label) for label in old.labels))

    def test_rational_receipt_and_corruption(self):
        steps = row.row_negative_steps(TIMES, PAIRS, EPS, 1, D_MINUS_50)
        graph = row.row_graph(TIMES, PAIRS, EPS, 1, D_MINUS_50)
        proof = next(p for p in islice(steps, len(graph.atoms) + 1) if p is not None)
        proof = json.loads(json.dumps(proof))
        self.assertTrue(row.verify_row(TIMES, PAIRS, EPS, 1, D_MINUS_50, proof))
        changed = dict(D_MINUS_50)
        changed[()] = -51
        self.assertFalse(row.verify_row(TIMES, PAIRS, EPS, 1, changed, proof))
        corrupted = deepcopy(proof)
        corrupted["multipliers"][0][1] = "0"
        self.assertFalse(row.verify_row(TIMES, PAIRS, EPS, 1, D_MINUS_50, corrupted))

    def test_positive_clearance_cannot_transfer_to_the_original_graph(self):
        # -incident_unit + 2*(incident_z-2) + x² + y² + (z-1)² = -2.
        # This receipt uses the clearance assumption and says nothing at zero.
        terms = {(): -1}
        graph = row.row_graph(TIMES, PAIRS, EPS, 0, terms, 2)
        ix = graph.labels.index
        squares = [[1, [[1, [[name, 1]]]]] for name in ("incident_x", "incident_y")]
        squares.append([1, [[1, [["incident_z", 1]]], [-1, []]]])
        proof = {"kind": row.nonexistence.DIRECT,
                 "multipliers": [[ix("incident_unit"), -1], [ix("incident_axial"), 2]],
                 "squares": squares}
        self.assertTrue(row.verify_row(TIMES, PAIRS, EPS, 0, terms, proof, 2))
        self.assertFalse(row.verify_row(TIMES, PAIRS, EPS, 0, terms, proof))
        self.assertFalse(row.verify_row(TIMES, PAIRS, EPS, 0, terms, proof, 1))

    def test_invalid_native_potential_or_margin_fails_closed(self):
        for terms in ({(("d", 2),): 1}, {(("bx", 1), ("g", 1)): 3},
                      {(("incident_z", 1),): 1}, {(("d", True),): 1},
                      {(("v2", 1), ("r2", 1)): 1}, {(("d", 1),): 0.5}):
            with self.subTest(terms=terms), self.assertRaises((TypeError, ValueError)):
                row.row_graph(TIMES, PAIRS, EPS, 0, terms)
        for index, floor in ((True, 0), (-1, 0), (2, 0), (0, -1), (0, 0.1)):
            with self.subTest(index=index, floor=floor), self.assertRaises((TypeError, ValueError)):
                row.row_graph(TIMES, PAIRS, EPS, index, {}, floor)

    def test_solver_hint_has_no_proof_value(self):
        for answer in ("pending", "unsat"):
            with patch.object(row.decision_backend, "_solve_graph", return_value=(answer, None)):
                self.assertIsNone(row.find_violation(TIMES, PAIRS, EPS, 0, {}, 1))


if __name__ == "__main__":
    unittest.main()
