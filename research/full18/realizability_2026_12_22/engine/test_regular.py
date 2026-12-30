"""End-to-end exact decisions, including fresh replay from saved fixtures."""
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
import unittest

from . import Problem, load, solve, verify
from . import contact


HERE = Path(__file__).resolve().parents[1]/"regular"


class RegularTests(unittest.TestCase):
    def test_saved_receipts(self):
        for name in ("nine_exact","noisy","step","limacon_1_2"):
            p = load(HERE/(name+".json"))
            r = json.loads((HERE/(name+"_receipt.json")).read_text(encoding="utf-8"))
            self.assertTrue(verify(p,r),name)
            r["status"] = "YES" if r["status"]=="NO" else "NO"
            self.assertFalse(verify(p,r),name)

    def test_contact_rechecks(self):
        p = load(HERE/"nine_exact.json")
        r = json.loads((HERE/"nine_exact_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(r["certificate"]["kind"],"contact_box")
        self.assertEqual(len(r["certificate"]["columns"]),18)
        self.assertEqual(p.epsilon,0)
        for key,val in (("columns",[1]*18),("columns",[True]+list(range(1,18))),
                        ("radius_bits",32),("bits",80),("center",["0"]*18)):
            bad = deepcopy(r)
            bad["certificate"][key] = val
            self.assertFalse(verify(p,bad))
        # Rebind a changed input explicitly. The interval proof itself must fail.
        changed = Problem([(29,31)]+list(p.points[1:]),0,times=p.slots)
        bad = deepcopy(r)
        bad["problem_sha256"] = changed.stamp
        self.assertFalse(verify(changed,bad))

    def test_blind_nine(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("numeric proposal unavailable")
        p = load(HERE/"nine_exact.json")
        r = solve(p,seconds=6)
        self.assertEqual(r["status"],"YES",r["run"])
        self.assertTrue(verify(p,r))

    def test_ties_and_unsolved(self):
        p = Problem([(6,8),(0,10)],3,times=[0,0])
        r = solve(p,uncapped=True,numeric=False)
        self.assertEqual(r["status"],"YES")
        self.assertTrue(verify(p,r))
        bad = deepcopy(r)
        bad["certificate"]["proof"]["status"]="NO"
        self.assertFalse(verify(p,bad))
        p = Problem(p.points,3-Q(1,10**40),times=p.slots)
        r = solve(p,uncapped=True,numeric=False)
        self.assertEqual(r["status"],"NO")
        self.assertTrue(verify(p,r))
        p = Problem([(10,0),(9,0)],0,mode="grid",deadline=".05")
        r = solve(p,numeric=False,boxes=0)
        self.assertEqual(r["status"],"UNKNOWN")
        self.assertFalse(verify(p,r))

    def test_partial_contact_and_other_bands(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("numeric proposal unavailable")
        p = load(HERE/"nine_exact.json")
        r = json.loads((HERE/"nine_exact_receipt.json").read_text(encoding="utf-8"))
        z = tuple(map(Q,r["certificate"]["center"]))
        x,y = p.points[0]
        # Pin one horizontal coordinate by closing two bands. All remaining
        # coordinates, at all other times, have to be checked on the box.
        q = Problem([(x-1,y),(x+1,y)]+list(p.points[1:]),1,times=(0,)+p.slots)
        cert = contact.certify(q,z)
        self.assertIsNotNone(cert)
        self.assertEqual(len(cert["columns"]),1)
        self.assertTrue(contact.verify(q,cert))
        s = Problem(list(q.points[:-1])+[(100,200)],1,times=q.slots)
        self.assertFalse(contact.verify(s,cert))

    def test_exact_geometry_first(self):
        a = [[0,2,-1,9],[1,1,7,2],[0,1,0,1],[1,-3,-1,0]]
        b,d = contact._inverse(a)
        self.assertGreater(d,0)
        for i in range(4):
            for j in range(4):
                self.assertEqual(sum(b[i][k]*a[k][j] for k in range(4)),d*(i==j))
