"""End-to-end checks including shuffled order and deliberately ambiguous patterns."""
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
import unittest
from . import recover,ambiguity

HERE=Path(__file__).resolve().parent


class BlindTests(unittest.TestCase):
    def _saved(self,key):
        root=HERE/"predictions"
        y,meta=recover.image_points(root/(key+".png"),mm_per_pixel=".03")
        d=json.loads((root/(key+"_image.json")).read_text(encoding="utf-8"))
        self.assertEqual(d["image"],meta)
        return y,d

    def test_replay_and_tamper(self):
        y,d=self._saved("p001")
        self.assertTrue(recover.verify(y[::-1]+y[:20],".1",d))
        self.assertFalse(recover.verify(y,".09",d))
        self.assertFalse(recover.verify(y+[(40,41)],".1",d))
        for key,value in (("status","FEASIBLE"),("upper_count",1),("lower_count",2),
                          ("model","free"),("exclusion",None)):
            self.assertFalse(recover.verify(y,".1",dict(d,**{key:value})))
        h=deepcopy(d)
        h["witness"]["hardware"]["r3"]="0"
        self.assertFalse(recover.verify(y,".1",h))

    def test_design_search(self):
        for k,n in (("p002",1),("p003",2),("p001",3)):
            y,_=self._saved(k)
            d=recover.solve(y[::-1],".1")
            self.assertEqual(d["status"],"MINIMUM")
            self.assertEqual(d["upper_count"],n)
            self.assertTrue(recover.verify(y,".1",d))

    def test_simpler_designs(self):
        for k,n in (("p101",1),("p102",1),("p103",3),("p104",2)):
            y,d=self._saved(k)
            self.assertTrue(recover.verify(y,".1",d))
            self.assertEqual(d["status"],"MINIMUM")
            self.assertEqual(d["lower_count"],n)
        self.assertEqual(self._saved("p103")[1]["exclusion"]["test"],"radial")

    def test_same_exact_circle(self):
        for n in (1,2,3):
            a,b=ambiguity.enclose(n)
            self.assertTrue(20<a<=b<200 and b-a<Q(1,10**22))

    def test_unsupported_target(self):
        # A disconnected set at small tolerance cannot be a continuous scan.
        # A failed search is deliberately left inconclusive.
        pts=[(-1,0),(0,3),(4,4)]
        result=recover.solve(pts,".01",cap=1,deep=False)
        self.assertEqual(result["status"],"UNKNOWN")
        self.assertIsNone(result["witness"])
        with self.assertRaises(ValueError):
            recover.solve([],".1")
        with self.assertRaises(ValueError):
            recover.solve(pts,"-.1")


if __name__=="__main__":
    unittest.main()
