"""Independent exact support enumeration and registration boundary cases."""
from fractions import Fraction as Q
from itertools import combinations
import json
from random import Random
import unittest

from research.full18.window_inverse_2026_12_22.translation import decide, verify


def _oracle(a,b,e):
    # At a feasible point, select a covering set of pairs. Its differences
    # fit a radius-e disk. Their minimum enclosing disk is supported by
    # one center, two antipodes, or three noncollinear boundary points.
    P=list({(u-x,v-y) for x,y in a for u,v in b})
    candidates=P[:]
    for (x,y),(u,v) in combinations(P,2):
        candidates.append((Q(x+u,2),Q(y+v,2)))
    for (x,y),(u,v),(s,t) in combinations(P,3):
        A,B,C,D=u-x,v-y,s-x,t-y
        den=2*(A*D-B*C)
        if den:
            g,h=A*A+B*B,C*C+D*D
            candidates.append((x+Q(g*D-h*B,den),y+Q(A*h-C*g,den)))
    for r,s in candidates:
        ok=lambda p,q:(p[0]+r-q[0])**2+(p[1]+s-q[1])**2<=e*e
        if (all(any(ok(p,q) for q in b) for p in a)
                and all(any(ok(p,q) for p in a) for q in b)):
            return True
    return False


class TranslationTests(unittest.TestCase):
    def check(self,a,b,e,status):
        d=json.loads(json.dumps(decide(a,b,e)))
        self.assertEqual(d["status"],status,(a,b,e))
        self.assertTrue(verify(a,b,e,d))
        self.assertTrue(verify(a[::-1]+a,b[::-1]+b,e,d))
        return d

    def test_empty_zero_and_binding(self):
        self.check([],[],0,"YES")
        self.check([(0,0)],[],1,"NO")
        a=[("0.2","1/3"),(0,0)]
        b=[(2,"4/3"),("1.8",1)]
        d=self.check(a,b,0,"YES")
        self.assertEqual(d["t"]["base"],["9/5","1"])
        self.assertFalse(verify(a,b,1,d))
        self.assertFalse(verify(b,a,0,d))
        self.check(a,b+[(2,0)],0,"NO")

    def test_tangent_and_reverse(self):
        # A one-sided check would allow matching the single point to an endpoint.
        a,b=[(0,0)],[(0,0),(0,2),(1,1)]
        self.check(a,b,1,"YES")
        self.check(b,a,1,"YES")
        self.check(a,b,1-Q(1,10**45),"NO")
        self.check([(0,0)],[(0,0),(6,8)],5,"YES")
        self.check([(0,0)],[(0,0),(6,8)],5-Q(1,10**40),"NO")

    def test_surds_and_cap(self):
        a,b=[(1,1),(2,0),(2,4)],[(1,0),(3,5)]
        d=self.check(a,b,"1.5","YES")
        self.assertNotEqual(d["t"]["radicand"],"0")
        self.check(b,a,"1.5","YES")
        d["t"]["base"][0]="100"
        self.assertFalse(verify(a,b,"1.5",d))
        d=decide(a,b,"1.5",max_pairs=0)
        self.assertEqual(d["status"],"UNKNOWN")
        self.assertFalse(verify(a,b,"1.5",d))
        self.assertEqual(decide(a,b,"1.5",max_pairs=100)["status"],"YES")
        self.assertEqual(decide([(1,0)],[(1,0),(4,0)],1,max_pairs=0)["status"],"NO")

    def test_exact_oracle(self):
        rng=Random(347991)
        def cloud():
            return [(rng.randrange(-3,4),rng.randrange(-3,4)) for _ in range(rng.randint(1,3))]
        for _ in range(250):
            a,b,e=cloud(),cloud(),Q(rng.randrange(0,9),2)
            self.check(a,b,e,"YES" if _oracle(a,b,e) else "NO")

    def test_invalid(self):
        for a,b,e in [([(0,1,2)],[],3),([(0,1)],[], -1),([("nan",1)],[],3)]:
            with self.assertRaises(ValueError):
                decide(a,b,e)
        with self.assertRaises(ValueError):
            decide([],[],1,max_pairs=True)
        self.assertFalse(verify([],[],1,{"status":"YES"}))


if __name__=="__main__":
    unittest.main()
