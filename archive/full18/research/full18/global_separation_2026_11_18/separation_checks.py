"""Public certificate replay, including one genuine optical support receipt.

The final test explicitly adds two affine halfspaces to the singleton graphs
to test the separation identity itself. Those halfspaces are test fixtures.
"""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as Q
from itertools import islice
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for directory in (HERE, HERE.parent / "feasibility_2026_11_18"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import row_oracle as row
import separation
from decide_workpiece import verify_result
from impossibility_checks import support_check


KIND = "geometry_affine_separation_v1"
N = 200
I, J = 17, 122
TIMES = tuple(Q(k - 64, 60) for k in range(N))
EPS = Q(1, 3)
RADIUS = 13 + 18 * 5 + 18 * 76 + 203 * 17500
PAIRS = tuple((RADIUS + 1, 0) if k == J else (0, 0) for k in range(N))
D = (("d", 1),)


def encoded(terms):
    return [[str(c), [list(power) for power in mon]] for mon, c in sorted(terms.items()) if c]


def entry(index, terms, proof):
    return {"row": index, "terms": encoded(terms), "nonnegativity": proof}


def receipt(*entries):
    return {"kind": KIND, "clearance": "0", "rows": list(entries)}


def direct_proof(index, terms, pairs=PAIRS):
    steps = row.row_negative_steps(TIMES, pairs, EPS, index, terms)
    limit = len(row.row_graph(TIMES, pairs, EPS, index, terms).atoms) + 1
    return next(p for p in islice(steps, limit) if p is not None)


def public_check(proof, pairs=PAIRS, times=TIMES, eps=EPS):
    return separation.verify_certificate(times, pairs, eps, proof)


class SeparationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        support = support_check([TIMES[J]], [PAIRS[J]], EPS)
        assert support and support["method"] == "screen_radius_support"
        cls.empty = {"kind": "empty_row_screen_support_v1", "support": support}
        cls.single = receipt(entry(J, {(): -1}, cls.empty))
        lower = {D: 1, (): -50}
        cls.prior = direct_proof(I, lower)
        cls.combined = receipt(entry(I, lower, cls.prior), entry(J, {D: -1, (): 49}, cls.empty))

    def test_real_sparse_certificate_on_200_rows(self):
        for cert in (self.single, self.combined):
            self.assertTrue(public_check(json.loads(json.dumps(cert))))
        changed = list(PAIRS)
        changed[J] = (0, 0)
        self.assertFalse(public_check(self.single, changed))
        self.assertFalse(public_check(self.combined, changed))
        # Closed outer support at equality supplies no strict contradiction.
        self.assertFalse(public_check(self.single, eps=1))

    def test_row_receipts_are_replayed(self):
        for field, value in (("global_radius_upper", "1"), ("sample", 11),
                             ("observed_squared_radius_lower", "0")):
            cert = deepcopy(self.single)
            cert["rows"][0]["nonnegativity"]["support"][field] = value
            self.assertFalse(public_check(cert))
        cert = deepcopy(self.combined)
        cert["rows"][0]["nonnegativity"]["multipliers"][0][1] = "0"
        self.assertFalse(public_check(cert))
        cert = deepcopy(self.single)
        cert["rows"][0]["nonnegativity"]["support"] = None
        self.assertFalse(public_check(cert, [(0, 0)] * N))

    def test_exact_normalization_and_affine_geometry(self):
        cert = deepcopy(self.combined)
        cert["rows"][1]["terms"] = encoded({D: -1, (): 50})
        # Both local claims still hold, but their sum is zero.
        self.assertFalse(public_check(cert))
        cert["rows"][1]["terms"] = encoded({D: Q(-999999999, 10**9), (): 49})
        self.assertFalse(public_check(cert))
        for factor in ((("bx", 1), ("g", 1)), (("d", 2),), (("k0_j1_H", 1),)):
            cert = receipt(entry(I, {factor: 1}, self.prior),
                           entry(J, {factor: -1, (): -1}, self.empty))
            self.assertFalse(public_check(cert))

    def test_bad_indices_and_raw_sample_candidates(self):
        for index in (-1, N, True):
            cert = deepcopy(self.single)
            cert["rows"][0]["row"] = index
            self.assertFalse(public_check(cert))
        duplicate = entry(J, {(): Q(-1, 2)}, self.empty)
        self.assertFalse(public_check(receipt(duplicate, duplicate)))
        cert = deepcopy(self.single)
        del cert["rows"][0]["nonnegativity"]
        self.assertFalse(public_check(cert))
        cert["rows"][0]["nonnegativity"] = {"status": "unsat"}
        self.assertFalse(public_check(cert))
        self.assertFalse(public_check(receipt()))

    def test_restricted_clearance_cannot_prove_the_original_claim(self):
        for margin in ("1/1000000", "-1", 0.0):
            cert = deepcopy(self.single)
            cert["clearance"] = margin
            self.assertFalse(public_check(cert))

    def test_proposal_completion_and_normal_public_replay(self):
        proposal = deepcopy(self.combined)
        for contribution in proposal["rows"]:
            del contribution["nonnegativity"]
        self.assertIsNone(separation.prove_proposal(TIMES, PAIRS, EPS, proposal, steps_per_row=2))
        result = separation.prove_proposal(TIMES, PAIRS, EPS, proposal, steps_per_row=1000)
        self.assertEqual(result["status"], "NO")
        self.assertTrue(verify_result(TIMES, PAIRS, EPS, json.loads(json.dumps(result))))
        self.assertFalse(verify_result(tuple(reversed(TIMES)), PAIRS, EPS, result))
        self.assertTrue(all("nonnegativity" not in part for part in proposal["rows"]))

    def test_optical_cover_needs_both_halves_and_the_original_cut(self):
        # The unmodified optical prior already forbids n1 <= 1. The left
        # proof uses its inherited cell bound; the right row is truly empty.
        proposal = {"kind": separation.COVER, "clearance": "0",
                    "tree": {"axis": "n1", "cut": "1",
                             "left": {"rows": [{"row": I, "terms": encoded({(): -1})}]},
                             "right": {"rows": [{"row": J, "terms": encoded({(): -1})}]}}}
        result = separation.prove_proposal(TIMES, PAIRS, EPS, proposal, steps_per_row=1000)
        self.assertTrue(verify_result(TIMES, PAIRS, EPS, result))
        cert = result["certificate"]
        left = cert["tree"]["left"]["rows"]
        self.assertEqual(left[0]["nonnegativity"]["kind"], row.nonexistence.DIRECT)
        self.assertFalse(public_check(receipt(*left)))
        for name, value in (("cut", "3/2"), ("cut", "2"), ("axis", "g")):
            altered = deepcopy(cert)
            altered["tree"][name] = value
            self.assertFalse(public_check(altered))
        missing = deepcopy(cert)
        del missing["tree"]["left"]
        self.assertFalse(public_check(missing))
        reversed_branches = deepcopy(cert)
        tree = reversed_branches["tree"]
        tree["left"], tree["right"] = tree["right"], tree["left"]
        self.assertFalse(public_check(reversed_branches))

    def test_abstract_disjoint_affine_fibers_through_real_replay_kernel(self):
        # Inject d >= 80 at one time, d <= 79 at another. The unaltered
        # center observations themselves are compatible with a flat scanner.
        pairs = [(0, 0)] * N
        builder = row.optical_graph.build_graph

        def add_fixture(single_time, observed, epsilon):
            graph = builder(single_time, observed, epsilon)
            bound = {TIMES[I]: {D: 1, (): -80}, TIMES[J]: {D: -1, (): 79}}
            imposed = bound.get(single_time[0])
            if imposed is None:
                return graph
            return replace(graph, atoms=(*graph.atoms, ("ge", imposed)),
                           labels=(*graph.labels, "abstract_geometry_fixture"))

        with patch.object(row.optical_graph, "build_graph", side_effect=add_fixture):
            left, right = {D: 1, (): -80}, {D: -1, (): 79}
            cert = receipt(entry(I, left, direct_proof(I, left, pairs)),
                           entry(J, right, direct_proof(J, right, pairs)))
            self.assertTrue(public_check(cert, pairs))
            self.assertFalse(public_check(cert, pairs, tuple(reversed(TIMES))))
        self.assertFalse(public_check(cert, pairs))


if __name__ == "__main__":
    unittest.main()
