"""Test full-prior lifted certificates on algebraic row fibers without scanner examples."""

from copy import deepcopy
import unittest
from unittest.mock import patch

if __package__:
    from . import agreement_cover as c
else:
    import agreement_cover as c

a = c.agreement
RECORD = ([0,1], [(0,0),(0,0)], 0)


def synthetic_graph(times, pairs, eps):
    """Row 0 has moment 56, row 1 has first optical coordinate zero."""
    builder = a.optics.Build()
    chart = {n: builder.var(n) for n in a.optics.NATIVE}
    for n in a.OPTICS:
        builder.interval(chart[n], -2, 2, "prior_" + n)
    if times[0] == 0:
        norm = sum((chart[n]*chart[n] for n in a.OPTICS), a.optics.Expr())
        builder.atom("eq", norm-56, "row_condition")
    else:
        builder.atom("eq", chart["v1"], "row_condition")
    for label in sorted(a.row_oracle.PHYSICAL_GUARDS):
        builder.atom("gt", 1, label)
    return a.optics.OpticalGraph(tuple(chart), tuple(builder.atoms), tuple(builder.labels),
                                a.optics.NATIVE, 20, ())


def certified_cuts():
    entries = []
    for i, direction, bound, sign in ((0, {"norm2":-1}, -54, 1),
                                      (1, {"v1":1}, 0, -1), (1, {"v1":-1}, 0, 1)):
        cut = a.Cut(i,direction,bound)
        graph = a.row_oracle.row_graph(*RECORD,i,cut.potential())
        proof = {"kind":a.row_oracle.nonexistence.DIRECT,"squares":[],
                 "multipliers":[[graph.labels.index("row_condition"),str(sign)],
                                [graph.labels.index("row_potential_negative"),"1"]]}
        entries.append({"row":i, "direction":direction, "bound":bound, "nonnegativity":proof})
    return entries


class CoverTests(unittest.TestCase):
    def test_complete_cover_replays_global_supports_once(self):
        with patch.object(a.optics, "build_graph", side_effect=synthetic_graph):
            cuts = certified_cuts()
            tree = c.build_lifted_cover(cuts, 1, max_nodes=3)
            self.assertEqual((tree["axis"], tree["cut"]), ("v1","0"))
            self.assertEqual(set(tree["left"]), {"multipliers"})
            self.assertEqual(set(tree["right"]), {"multipliers"})
            receipt = {"kind":c.KIND, "clearance":0, "cuts":cuts, "tree":tree}
            with patch.object(c.separation,"_valid_row", wraps=c.separation._valid_row) as replay:
                self.assertTrue(c.verify_lifted_certificate(*RECORD, receipt))
                self.assertEqual(replay.call_count, len(cuts))
            broken = deepcopy(receipt)
            broken["cuts"][0]["row"] = 1
            self.assertFalse(c.verify_lifted_certificate(*RECORD,broken))
            broken = deepcopy(receipt)
            del broken["cuts"][2]["nonnegativity"]
            self.assertFalse(c.verify_lifted_certificate(*RECORD,broken))
            del tree["right"]
            self.assertFalse(c.verify_lifted_certificate(*RECORD,receipt))

    def test_resource_limits_and_original_prior(self):
        with patch.object(a.optics,"build_graph",side_effect=synthetic_graph):
            cuts = certified_cuts()
        self.assertIsNone(c.build_lifted_cover(cuts,0))
        self.assertIsNone(c.build_lifted_cover(cuts,1,max_nodes=2))
        self.assertIsNone(c.build_lifted_cover(cuts,100,max_nodes=0))
        self.assertIsNone(c.build_lifted_cover(cuts,1,axis_order=a.OPTICS[::-1]))
        with self.assertRaises(ValueError):
            c.build_lifted_cover(cuts,1,axis_order=("v1",)*14)
        with self.assertRaises(ValueError):
            c.build_lifted_cover(cuts,False)
        with self.assertRaises(ValueError):
            c.build_lifted_cover(cuts,1,max_nodes=-1)

    def test_reject_malformed_tree_and_unauthorized_guard_floor(self):
        with patch.object(a.optics,"build_graph",side_effect=synthetic_graph):
            cuts = certified_cuts()
            tree = c.build_lifted_cover(cuts,1)
            receipt = {"kind":c.KIND,"clearance":0,"cuts":cuts,"tree":tree}
            for field, value in (("clearance",1),("kind","other"),("cuts",[])):
                self.assertFalse(c.verify_lifted_certificate(*RECORD, receipt | {field:value}))
            for node in ({"multipliers":{"cut_0":"-1"}}, tree | {"axis":"d"},
                         tree | {"cut":"2"}, tree | {"right":tree["left"]}):
                self.assertFalse(c.verify_lifted_certificate(*RECORD,receipt | {"tree":node}))
            self.assertFalse(c.verify_lifted_certificate([],[],0,receipt))


if __name__ == "__main__":
    unittest.main()
