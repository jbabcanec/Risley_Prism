"""Check the shared design, its proof binding and the drift equivalence."""
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
import unittest
from . import closed_radial,drift,shared
from research.full18.realizability_2026_12_22.engine.problem import read_json

HERE = Path(__file__).resolve().parent


class SharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points = dict(closed_radial.archived())
        cls.data = read_json(HERE/"shared.json")

    def test_joint(self):
        self.assertTrue(shared.verify(self.points,self.data))
        for key,d in self.data.items():
            h = d["hardware"]
            self.assertEqual(Q(h["r1"]),Q(7,120))
            self.assertEqual((Q(h["phase1_turns"]),Q(h["phase2_turns"])),
                             (Q(3,400),Q(-187,720)))
            self.assertEqual(Q(h["v2_hz"])/Q(h["v1_hz"]),
                             int(key.split("_")[-1].replace("m","-")))

    def test_tamper(self):
        for target,new in (("r1","1/19"),("phase2_turns","0"),("v1_hz","0")):
            bad = deepcopy(self.data)
            bad["limacon_1_2"]["hardware"][target] = new
            self.assertFalse(shared.verify(self.points,bad))
        bad = deepcopy(self.data)
        bad["limacon_1_2"]["progress_ms"][1] += 100
        self.assertFalse(shared.verify(self.points,bad))
        self.assertFalse(shared.verify(self.points,self.data,".01"))
        del bad["trifolium_1_m2"]
        self.assertFalse(shared.verify(self.points,bad))

    def test_drift(self):
        points = [(0,0),(3,4)]
        self.assertTrue(drift.possible(points,1,".5",metric="euclidean"))
        self.assertFalse(drift.possible(points,1,".4999",metric="euclidean"))
        self.assertTrue(drift.possible(points,1,0))
        with self.assertRaises(ValueError):
            drift.possible(points,1,-1)

    def test_strict_bounds(self):
        rows = read_json(HERE/"receipts.json")
        for (name,pts),n in zip(self.points.items(),[39316,25112,58136,45634],strict=True):
            low = rows[name]["axis"]["lower"]
            d = drift.necessary_drift(pts,".01",low)
            self.assertEqual(d,Q(n,10**6))
            self.assertFalse(drift.possible(pts,".01",d))
            self.assertTrue(drift.possible(pts,".01",d+Q(2,10**6)))
            with self.assertRaises(ValueError):
                drift.necessary_drift(pts,".1",low)


if __name__=="__main__":
    unittest.main()
