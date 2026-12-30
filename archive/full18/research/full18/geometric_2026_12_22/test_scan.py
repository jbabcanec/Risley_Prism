"""Tests for the untimed decision boundary and archived proof replay."""
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
import unittest
from research.full18.geometric_2026_12_22 import cap,scan,study,pathproof,closed_radial
from research.full18.realizability_2026_12_22.engine.problem import read_json

HERE=Path(__file__).resolve().parent


class CurveTests(unittest.TestCase):
    def test_zero_and_no_decision(self):
        static=[(2,3)]*4
        r=scan.solve(static,0)
        self.assertEqual(r["status"],"YES")
        self.assertTrue(scan.verify(static,0,r))
        p=[(0,0),(1,1),(0,0),(1,2)]
        r=scan.solve(p,0)
        self.assertEqual(r["status"],"NO")
        self.assertTrue(scan.verify(p,0,r))
        self.assertFalse(scan.verify(p,1,r))
        p=[(0,0),(1,0)]
        r=scan.solve(p,0)
        self.assertEqual(r["status"],"UNKNOWN")
        self.assertFalse(scan.verify(p,0,r))

    def test_repeat_is_optional(self):
        pts=read_json(HERE/"rose.json")["observations"]
        r=scan.solve(pts,".01",full_period=True)
        self.assertEqual(r["status"],"NO")
        self.assertTrue(scan.verify(pts,".01",r,full_period=True))
        self.assertFalse(scan.verify(pts,".01",r))
        r["full_period"]=False
        self.assertFalse(scan.verify(pts,".01",r))
        self.assertEqual(scan.periods((Q(3,14),Q(2,7),Q(0)),[Q(0),Q(28)]),2)

    def test_metric_and_schedule_tamper(self):
        pts=read_json(HERE/"rose.json")["observations"]
        r=read_json(HERE/"receipts.json")["rose_1_10"]["axis"]["upper"]
        self.assertTrue(scan.verify(pts,".1",r,full_period=True))
        bad=deepcopy(r)
        bad["metric"]="euclidean"
        self.assertFalse(scan.verify(pts,".1",bad,metric="euclidean",full_period=True))
        bad=deepcopy(r)
        bad["certificate"]["progress_s"][55]="0"
        self.assertFalse(scan.verify(pts,".1",bad,full_period=True))
        bad=deepcopy(r)
        bad["certificate"]["proof_budget_mm"]="1"
        self.assertFalse(scan.verify(pts,".1",bad,full_period=True))
        bad=deepcopy(r)
        bad["certificate"]["hardware"]["v1_hz"]="-1/3"
        self.assertFalse(scan.verify(pts,".1",bad,full_period=True))

    def test_norms(self):
        x=[0]*9+[Q(3,2)]*3+[100,5,0,0,0,0]
        row=[(3,4)]*2
        self.assertIsNone(pathproof.certify(x,[0,1],row,4))
        c=pathproof.certify(x,[0,1],row,4,metric="axis")
        self.assertTrue(pathproof.verify(x,[0,1],row,4,c,metric="axis"))
        self.assertFalse(pathproof.verify(x,[0,1],row,4,c))

    def test_cap(self):
        self.assertGreater(min(cap.reserve()),Q(1,20))
        r=cap.bound([(0,0),(1,0),(1,1)],".01")
        self.assertEqual(r["pieces"],800)
        self.assertLess(cap.constants(800,".02")["turn_cap"],r["turn_cap"])
        with self.assertRaises(ValueError):
            cap.bound([(0,0),(1,1)],0)

    def test_study(self):
        data=read_json(HERE/"receipts.json")
        for name,y in closed_radial.archived():
            row=data[name]
            study.check(y,row)
            h=row["axis"]["upper"]["certificate"]["hardware"]
            self.assertEqual(Q(h["r3"]),0)
            self.assertEqual(Q(h["v2_hz"])/Q(h["v1_hz"]),
                             int(name.split("_")[-1].replace("m","-")))
