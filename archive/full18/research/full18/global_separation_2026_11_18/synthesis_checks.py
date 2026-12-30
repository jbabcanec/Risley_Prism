"""Check the quantified synthesis encoding, fixed-basis decisions and rationalization."""

from fractions import Fraction as Q
from io import StringIO
import json
from math import comb
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import synthesize as synth
else:
    import synthesize as synth

from decide_workpiece import verify_result


BX = (("bx", 1),)
V1 = (("v1", 1),)
MIXED = (("bx", 1), ("v1", 1))


def symbolic_row(times, pairs, eps, row, poly, floor):
    """A compact two-coordinate analogue. Each original row pins bx to its x reading."""
    atoms = (("eq", {BX: Q(1), (): -pairs[row][0]}),
             ("ge", {V1: Q(1)}), ("ge", {V1: Q(-1), (): Q(1)}),
             ("gt", {}))
    return synth.row_oracle.optical_graph.OpticalGraph(
        ("v1", "bx"), atoms, ("pin", "lower", "upper", "row_potential_negative"),
        ("v1", "bx"), 20, ())


class SynthesisChecks(unittest.TestCase):
    def test_degree_and_domain(self):
        for degree in (0, 1, 2):
            basis = synth.degree_basis(degree)
            self.assertEqual(len(basis), 5*comb(14+degree, degree))
            self.assertIn((), basis)
            for mon in basis:
                self.assertLessEqual(sum(e for x, e in mon if x in synth.master.GEOMETRY), 1)
                self.assertLessEqual(sum(e for x, e in mon if x not in synth.master.GEOMETRY), degree)
        self.assertIn(MIXED, synth.degree_basis(1))
        for kwargs in [dict(degree=-1), dict(basis=[BX]), dict(degree=0, basis=[()]),
                       dict(basis=[(), (("d", 2),)]), dict(bounds={"bx": (0, 1)}),
                       dict(bounds={"v1": (1, 0)}), dict(rows=[0, 0]), dict(rows=[True])]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                synth.build_problem([0], [[0, 0]], 0, **kwargs)

    def test_independent_original_graphs_and_shared_coefficients(self):
        times, pairs = [0, 5, "1/60"], [[4, 2], [-3, 9], [3, 7]]
        box = {"v1": ("-1/2", 0)}
        task = synth.build_problem(times, pairs, "1/11", basis=[(), MIXED], clearance="1/37",
                                   bounds=box, rows=[2, 0])
        out = StringIO()
        task.write_smt2(out)
        smt = out.getvalue()
        self.assertEqual(smt.count("(declare-const "), 4)
        self.assertIn("(assert (= (+ c_0_0 c_2_0) (- 1)))", smt)
        self.assertIn("(assert (= (+ c_0_1 c_2_1) 0))", smt)
        z3, _ = synth.master._arithmetic()
        parsed = z3.parse_smt2_string(smt)
        self.assertEqual(len(parsed), 4)
        for i, q in zip((0, 2), list(parsed)[2:], strict=True):
            graph = synth.separation._bounded_graph(times, pairs, "1/11", i, {}, "1/37",
                                                    dict(task.bounds))
            expected = [f"ray{i}__{name}" for name in graph.variables]
            self.assertEqual([q.var_name(j) for j in range(q.num_vars())], expected)
            self.assertTrue(q.is_forall() and z3.is_implies(q.body()))
            self.assertEqual(q.body().arg(0).num_args(), len(graph.atoms)-1)
            self.assertEqual(q.body().arg(1).decl().kind(), z3.Z3_OP_GE)
            self.assertIn(f"(* c_{i}_1 ray{i}__bx ray{i}__v1)", smt)
        self.assertNotIn("ray0__s1_tick_re", smt)
        self.assertIn("ray2__s1_tick_re", smt)

    def test_quantified_synthesis_and_original_ordinals(self):
        times, pairs = [0, 1, 2], [[0, 0], [99, 6], [1, 2]]
        with patch.object(synth.row_oracle, "row_graph", symbolic_row):
            def run(basis, **kwargs):
                return synth.build_problem(times, pairs, 0, rows=[0, 2], basis=basis, **kwargs).search(3)
            self.assertEqual(run([()])["status"], "NO_SEPARATOR_IN_BASIS")
            result = run([(), BX])
            self.assertEqual(result["status"], "RATIONAL_PROPOSAL")
            coeffs = {r["row"]: {tuple(map(tuple, m)): Q(c) for c, m in r["terms"]}
                      for r in result["potentials"]}
            self.assertEqual(set(coeffs), {0, 2})
            self.assertEqual(sum(p.get((), 0) for p in coeffs.values()), -1)
            self.assertEqual(sum(p.get(BX, 0) for p in coeffs.values()), 0)
            self.assertGreaterEqual(coeffs[0].get((), 0), 0)
            self.assertGreaterEqual(coeffs[2].get((), 0) + coeffs[2].get(BX, 0), 0)
            box_result = run([()], bounds={"v1": (2, 3)})
            self.assertEqual(box_result["status"], "RATIONAL_PROPOSAL")
            self.assertEqual(box_result["bounds"], {"v1": ["2", "3"]})

    def test_algebraic_coefficients_and_empty_workpiece(self):
        z3, _ = synth.master._arithmetic()
        a = z3.simplify(z3.Sqrt(2))
        coeffs = [[z3.RealVal(0), a], [z3.RealVal(-1), z3.simplify(-a)]]
        rounded = synth._rationalize(z3, coeffs, ((), BX))
        u, v = rounded
        self.assertEqual([u[j]+v[j] for j in range(2)], [-1, 0])
        self.assertGreater(u[0], 0)             # row bx=0
        self.assertGreater(v[0]-v[1], 0)        # row bx=-1
        self.assertEqual(synth.build_problem([], [], 0).search(2)["status"],
                         "NO_SEPARATOR_IN_BASIS")

    def test_proof_cli_returns_public_receipt_for_the_full_record(self):
        # Supply a deterministic candidate at the solver boundary. Both the
        # optical row proof and the ordinary public decision replay run in full.
        record = {"timestamps": [0, 1], "observations": [[0, 0], [10**8, 0]], "epsilon": 0}
        raw = {"status": "RATIONAL_PROPOSAL", "rows": [1], "bounds": {}, "clearance": "0",
               "potentials": [{"row": 1, "terms": [["-1", []]]}]}
        with TemporaryDirectory() as temp:
            src, dst = Path(temp)/"workpiece.json", Path(temp)/"result.json"
            src.write_text(json.dumps(record), encoding="utf-8")
            argv = ["synthesize.py", str(src), "--rows", "1", "--degree", "0",
                    "--search-seconds", "2", "--prove", "--steps-per-row", "2", "--output", str(dst)]
            with patch.object(sys, "argv", argv), patch.object(synth.SynthesisProblem, "search",
                                                               return_value=raw):
                synth.main()
            result = json.loads(dst.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "NO")
        self.assertEqual(result["certificate"]["rows"][0]["row"], 1)
        self.assertTrue(verify_result(*synth.normalize(record["timestamps"], record["observations"], 0),
                                      result))
        self.assertNotIn("nonnegativity", raw["potentials"][0])

    def test_prove_preserves_search_result_when_no_full_receipt_is_available(self):
        raw = {"status": "RATIONAL_PROPOSAL", "potentials": [{"row": 0, "terms": [["-1", []]]}]}
        args = ([0], [(0, 0)], 0)
        for kwargs, expected in [({"bounds": {"n1": (0, 1)}}, "REQUIRES_OPTICAL_COVER"),
                                 ({"clearance": 2}, "CLEARANCE_NOT_AUTHORIZED"),
                                 ({}, "ROW_PROOF_BUDGET_EXHAUSTED")]:
            problem = synth.build_problem(*args, **kwargs)
            actual = raw | {"rows": [0], "clearance": str(problem.clearance),
                            "bounds": {k: list(map(str, v)) for k, v in problem.bounds}}
            with self.subTest(expected=expected), patch.object(synth.SynthesisProblem, "search",
                                                              return_value=actual):
                result = problem.search_and_prove(1, steps_per_row=1)
                self.assertEqual(result, actual | {"proof_status": expected})
        for status in ("SEARCH_INCONCLUSIVE", "NO_SEPARATOR_IN_BASIS"):
            actual = {"status": status, "rows": [0]}
            with patch.object(synth.SynthesisProblem, "search", return_value=actual):
                self.assertEqual(problem.search_and_prove(1), actual | {"proof_status": "NO_PROPOSAL"})


if __name__ == "__main__":
    unittest.main()
