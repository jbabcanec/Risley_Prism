"""Exact construction and local-to-global proof checks, independent of scan benchmarks."""

from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
from math import prod
import unittest

if __package__:
    from . import agreement_cover, anchored as a
else:
    import agreement_cover
    import anchored as a


def center(**overrides):
    return dict.fromkeys(a.agreement.OPTICS, 0) | overrides


def value(poly, chart):
    return sum(v*prod(chart[n]**k for n, k in m) for m, v in poly.items())


def entry(row, bias, **weights):
    return {"row": row, "terms": [[str(bias), []]] +
            [[str(v), [[n, 1]]] for n, v in weights.items()]}


class AnchoredChecks(unittest.TestCase):
    def test_expansion_and_open_radius(self):
        c = center(v2=Q(1, 7), n1=Q(3, 2))
        scores = [entry(4, 0, bx=1), entry(1, -1, bx=-1)]
        family = a.anchored_cuts(c, scores, lambdas={4: 1, 1: 0})
        self.assertEqual(family.radius_squared, 1)
        self.assertEqual(tuple(cut.row for cut in family.cuts), (4, 1))
        for offset, bx in product((Q(-1, 3), Q(0), Q(1), Q(7, 3)), (-1, 0, 4)):
            x = c | {"v1": offset, "bx": bx}
            self.assertEqual([value(cut.potential(), x) for cut in family.cuts],
                             [bx + offset**2, -1-bx])
        # With bx=-1 all inequalities meet exactly on the spherical boundary.
        point_box = {n: (v, v) for n, v in c.items()}
        for offset in (Q(0), Q(3, 4), Q(1)):
            box = point_box | {"v1": (offset, offset)}
            found = a.agreement.find_outer_conflict(family.cuts, box=box)
            self.assertEqual(found is not None, offset**2 < family.radius_squared)

    def test_conservative_weight_from_native_geometry(self):
        weights = {"bx": Q(-1, 2), "by": 2, "d": -1, "g": 3}
        scores = [entry(6, 3, **weights), entry(3, -4, **{k: -v for k, v in weights.items()})]
        r2 = Q(2, 9)
        family = a.anchored_cuts(center(), scores, neighborhood_radius_squared=r2)
        # Independently enumerate all native geometry vertices, with both slope signs.
        corners = list(product((-5, 5), (-5, 5), (50, 200), (2, 15)))
        affine = [3 + sum(v*w for v, w in zip(q, weights.values())) for q in corners]
        expected = [max(0, -min(affine))/r2, max(0, 1+max(affine))/r2]
        self.assertEqual([-cut.direction.get("norm2", 0) for cut in family.cuts], expected)
        self.assertEqual(family.radius_squared, 1/sum(expected))
        feasible = a.anchored_cuts(center(), [entry(0, 1), entry(1, -2)],
                                   neighborhood_radius_squared=1)
        self.assertNotIn("norm2", feasible.cuts[0].direction)

    def test_compiled_lp_certificate_uses_global_ordinals_and_faces(self):
        c = center(n1=Q(3, 2), v3=Q(1, 17))
        family = a.anchored_cuts(c, [entry(7, 0, bx=1), entry(2, -1, bx=-1)],
                                 lambdas={7: "1/3", 2: "2/3"})
        unused = a.agreement.Cut(7, {"d": 1}, 200)
        pool = (unused, unused, family.cuts[1], unused, family.cuts[0])
        box = {n: (v, v) for n, v in c.items()}
        inner = box | {"v1": (0, Q(1, 2)), "v2": (Q(-1, 3), 0)}
        proof = a.ball_conflict(c, pool, inner, indices=[4, 2])
        expected = {"cut_4": "36/23", "cut_2": "36/23", "secant": "36/23",
                    "upper_v1": "18/23", "lower_v2": "12/23"}
        self.assertEqual(proof, expected)
        self.assertTrue(a.agreement.verify_outer_conflict(pool, proof, box=inner))
        self.assertFalse(a.agreement.verify_outer_conflict(pool, proof | {"cut_4": "0"}, box=inner))
        for endpoint in (1, Q(1000001, 1000000)):
            self.assertIsNone(a.ball_conflict(c, pool, box | {"v1": (0, endpoint)}, indices=[2, 4]))
        for bad in ([2, 2], [7, 2], [1, 2]):
            with self.assertRaises(ValueError):
                a.ball_conflict(c, pool, inner, indices=bad)
        wrong_center = c | {"n1": 0}
        with self.assertRaises(ValueError):
            a.ball_conflict(wrong_center, pool, inner, indices=[2, 4])
        everywhere = a.anchored_cuts(c, [entry(8, -1)], lambdas={8: 0})
        proof = a.ball_conflict(c, everywhere.cuts, None)
        self.assertEqual(proof, {"cut_0": "1"})
        self.assertTrue(a.agreement.verify_outer_conflict(everywhere.cuts, proof))

    def test_nested_global_support_binds_every_assumption(self):
        record = ([0], [(0, 0)], 0)
        c, box = center(), {"n1": [-1, 1]}
        terms = entry(0, -1)["terms"]
        poly = a.anchored_cuts(c, [entry(0, -1)], lambdas={0: 1}).cuts[0].potential()
        graph = a.separation._bounded_graph(*record, 0, {(): Q(-1)}, 0, box)
        # n1 >= 13/10 in the original prior, n1 <= 1 inside this local box.
        local = {"kind": a.agreement.row_oracle.nonexistence.DIRECT, "squares": [],
                 "multipliers": [[graph.labels.index(label), "1"]
                                 for label in ("n1_lower", "cell_upper_n1")]}
        proof = {"kind": a.KIND, "center": c, "bounds": box, "affine_terms": terms,
                 "penalty": "1", "local_proof": local}
        self.assertTrue(a.verify_anchored(*record, 0, poly, proof, 0))
        self.assertTrue(a.separation._valid_row(*record, 0, poly, proof, 0, {}))
        for mutation in ({"center": c | {"v2": 1}}, {"bounds": {}}, {"bounds": {"n1": [0, 1]}},
                         {"bounds": {"n1": [-1, 2]}}, {"bounds": box | {"g": (0, 1)}},
                         {"local_proof": proof}, {"affine_terms": entry(0, 0, v1=1)["terms"]}):
            self.assertFalse(a.verify_anchored(*record, 0, poly, proof | mutation, 0))
        # At face distance 1, equality of the outside bound suffices. Any smaller
        # coefficient is rejected even when the claimed polynomial matches it.
        small = Q(10**40-1, 10**40)
        weaker = a.anchored_cuts(c, [entry(0, -1)], lambdas={0: small}).cuts[0].potential()
        self.assertFalse(a.verify_anchored(*record, 0, weaker, proof | {"penalty": str(small)}, 0))
        changed = deepcopy(proof)
        changed["local_proof"]["multipliers"][0][1] = "0"
        self.assertFalse(a.verify_anchored(*record, 0, poly, changed, 0))

    def test_zero_weight_and_unproved_candidates(self):
        family = a.anchored_cuts(center(), [entry(7, -1)], lambdas={7: 0})
        self.assertIsNone(family.radius_squared)
        self.assertEqual(family.cuts[0].potential(), {(): -1})
        # The outer LP is contradictory conditional on this false global cut.
        tree = agreement_cover.build_lifted_cover(family.cuts, 0)
        self.assertIsNotNone(tree)
        candidate = {"kind": agreement_cover.KIND, "clearance": "0", "tree": tree,
                     "cuts": [{"row": 7, "direction": {}, "bound": "-1"}]}
        self.assertFalse(agreement_cover.verify_lifted_certificate([0]*8, [(0, 0)]*8, 0, candidate))

    def test_rejects_unusable_inputs(self):
        scores = [entry(0, -1)]
        for c, rows, opts in [
                ({}, scores, {"lambdas": {0: 1}}), (center(), [], {"lambdas": {}}),
                (center(), scores, {"lambdas": {0: -1}}), (center(), scores, {"lambdas": {0: 0.1}}),
                (center(), scores, {"lambdas": {False: 1}}), (center(), scores, {}),
                (center(), scores, {"neighborhood_radius_squared": 0}),
                (center(), [entry(0, -1, v2=1), entry(1, 0, v2=-1)], {"lambdas": {0: 1, 1: 1}}),
                (center(), [entry(0, 0)], {"lambdas": {0: 1}}),
                (center(), scores*6, {"lambdas": {0: 1}})]:
            with self.subTest(opts=opts), self.assertRaises((ValueError, TypeError)):
                a.anchored_cuts(c, rows, **opts)


if __name__ == "__main__":
    unittest.main()
