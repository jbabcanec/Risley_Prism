"""Continuous-motion regressions with exact, independently known geometry."""
from copy import deepcopy
from fractions import Fraction as Q
import json
import unittest

from research.full18.geometric_2026_12_22.pathproof import (
    _interpolation, certify, verify,
)
from research.full18.realizability_2026_12_22.engine import Problem
from research.full18.realizability_2026_12_22.engine.proof import witness


# At zero phase the outgoing components are (40/401, 0, 399/401).
# With zero transverse entry and d=399/4 this gives an exact 10 mm circle.
CIRCLE = [0,0,1,0,0,Q(16,81),0,0,0,1,1,Q(3,2),Q(399,4),5,0,0,0,0]
QUARTER = (0,Q(1,4))
CHORD = [(10,0),(0,10)]


class PathTests(unittest.TestCase):
    def test_circle_sagitta_and_subdivision(self):
        # At the midpoint the error is 10 - sqrt(50) mm.
        self.assertGreater((10-Q("2.928"))**2,50)
        self.assertLess((10-Q("2.929"))**2,50)
        self.assertIsNone(certify(CIRCLE,QUARTER,CHORD,"2.928"))
        self.assertIsNone(certify(CIRCLE,QUARTER,CHORD,"2.929",max_depth=0))
        self.assertIsNone(certify(CIRCLE,QUARTER,CHORD,"2.929",max_nodes=1))
        cert = certify(CIRCLE,QUARTER,CHORD,"2.929")
        self.assertGreater(cert["depth"],0)
        self.assertGreater(Q(cert["upper_mm"]),Q("2.928"))
        self.assertLessEqual(Q(cert["upper_mm"]),Q("2.929"))
        self.assertEqual(cert["nodes"],2*cert["leaves"]-1)
        self.assertTrue(verify(CIRCLE,QUARTER,CHORD,"2.929",json.loads(json.dumps(cert))))

    def test_hidden_excursion(self):
        # The endpoint-only check accepts this complete unintended loop.
        y = [(10,0),(10,0)]
        p = Problem(y,".01",times=[0,1])
        self.assertIsNotNone(witness(p,CIRCLE,p.slots))
        self.assertIsNone(certify(CIRCLE,p.slots,y,p.epsilon))

    def test_hidden_travel_failure(self):
        # Normals rotate, indices equal one, spot constant. Air travel
        # vanishes only at integer times. Both supplied endpoints are safe.
        x = [1,0,0,Q(1,10),0,0,0,0,0,1,1,1,100,Q(1,2),0,0,5,0]
        y = [(5,0),(5,0)]
        p = Problem(y,0,times=["-.01",".01"])
        self.assertIsNotNone(witness(p,x,p.slots))
        self.assertIsNone(certify(x,p.slots,y,0))
        safe = [Q(1,4),Q(3,4)]
        cert = certify(x,safe,y,0)
        self.assertFalse(cert["global_travel"])
        self.assertGreater(cert["depth"],0)
        self.assertTrue(verify(x,safe,y,0,cert))

    def test_euclidean_not_coordinate_error(self):
        x = [0]*9+[1]*3+[100,5,0,0,0,0]
        y = [(".003",".004"),(".003",".004")]
        self.assertIsNone(certify(x,[0,1],y,".0049"))
        cert = certify(x,[0,1],y,".0051")
        self.assertGreaterEqual(Q(cert["upper_mm"]),Q(".005"))
        self.assertTrue(verify(x,[0,1],y,".0051",cert))

    def test_binding_and_scope(self):
        cert = certify(CIRCLE,QUARTER,CHORD,3)
        for key, value in (("kind","other"),("nodes",0),("depth",0),("upper_mm","0"),
                           ("acceleration_upper_mm_s2","0"),("global_travel",False),
                           ("input_sha256",""),("bits",True),("extra","field")):
            copy = deepcopy(cert)
            copy[key] = value
            self.assertFalse(verify(CIRCLE,QUARTER,CHORD,3,copy))
        self.assertFalse(verify(CIRCLE,QUARTER,CHORD,4,cert))
        self.assertFalse(verify(CIRCLE,(1,Q(5,4)),CHORD,3,cert))
        self.assertFalse(verify(CIRCLE,QUARTER,CHORD,3,None))
        self.assertIsNone(certify([4]+CIRCLE[1:],QUARTER,CHORD,3))
        for t in ([],[0],[1,1],[2,1]):
            with self.assertRaises(ValueError):
                certify(CIRCLE,t,CHORD,3)
        with self.assertRaises(ValueError):
            certify(CIRCLE,QUARTER,CHORD,-1)
        with self.assertRaises(ValueError):
            certify(CIRCLE,QUARTER,CHORD,1,bits=0)

    def test_quadratic_rounding(self):
        for a,b in ((0,0),(2,40),(40,2),(13,15)):
            for M in (0,1,13,101,2048):
                dt = Q(1,3)
                bound = _interpolation(a,b,M,dt)
                for j in range(65):
                    u = Q(j,64)
                    self.assertGreaterEqual(bound,a*(1-u)+b*u+M*dt**2*u*(1-u)/2)


if __name__=="__main__":
    unittest.main()
