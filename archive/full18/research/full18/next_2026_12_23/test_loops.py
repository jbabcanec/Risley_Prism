"""Exact continuous-time regressions, including a cross-check by signed walks."""
import unittest
from fractions import Fraction as Q
from itertools import combinations
if __package__:
    from . import loops,closed
else:
    import loops,closed

def horizontal(x,y=None):
    return ((0,x,x if y is None else y),(1,x,x if y is None else y))

def copies(x):
    return [horizontal(x+i) for i in (-1,0,1)]

class Loops(unittest.TestCase):
    def check(self,s,t):
        p=loops.solve(s,t)
        self.assertTrue(p)
        self.assertEqual(p[0][0],0)
        self.assertEqual(p[-1][0]%1,0)
        self.assertEqual(p[0][1],p[-1][1])
        for (a,x),(b,y) in zip(p,p[1:]):
            self.assertGreater(b,a)
            self.assertLessEqual(5*abs(y-x),b-a)
            k=a//1
            self.assertTrue(any(
                l[0]<=a-k<b-k<=r[0] and
                all(lo<=v<=hi for (_,lo,hi),v in
                    [(loops.at((l,r),a-k),x-j),(loops.at((l,r),b-k),y-j)])
                for slab in s for l,r in slab for j in range(x//1-1,x//1+2)))
        for target in t:
            self.assertTrue(any(
                h[0][0]<=a-k<=h[1][0] and
                loops.at(h,a-k)[1]<=x-j<=loops.at(h,a-k)[2]
                for a,x in p for h in target for j in range(x//1-1,x//1+2)
                for k in (a//1,a//1-1)))
        return p

    def test_interior_singleton(self):
        s=[[horizontal(0)]]
        p=self.check(s,[[((0,-1,-1),(1,2,2))]])
        self.assertIn((Q(1,3),0),p)

    def test_pinched_maximum(self):
        h=Q(1,2)
        s=[[((0,0,0),(h,0,1))],[((h,0,1),(1,0,0))]]
        q=Q(1,10)
        self.check(s,[[horizontal(q)]])
        self.assertIsNone(loops.solve(s,[[horizontal(q+Q(1,10**100))]]))

    def test_need_many_turns(self):
        s=[[horizontal(-1,2)]]
        t=[copies(Q(0)),copies(Q(1,2))]
        p=self.check(s,t)
        self.assertGreaterEqual(p[-1][0],5)

    def test_split_and_reconnect(self):
        s=[[((0,x,x),(Q(1,2),Q(1,10),Q(1,10))) for x in (0,Q(1,5))],
           [((Q(1,2),Q(1,10),Q(1,10)),(1,x,x)) for x in (0,Q(1,5))]]
        self.check(s,[[horizontal(0)],[horizontal(Q(1,5))]])

    def test_wrap_and_island(self):
        r=Q(1,10)
        s=[[horizontal(k-r,k+r) for k in range(-1,3)]+[horizontal(Q(1,2))]]
        self.check(s,[copies(1-r),copies(r)])
        self.assertIsNone(loops.solve(s,[copies(r),copies(Q(1,2))]))

    def test_no_closed_lift(self):
        s=[[((0,Q(k,5),Q(k,5)),(1,Q(k+1,5),Q(k+1,5))) for k in range(-5,10)]]
        self.assertIsNone(loops.solve(s,[]))

    def test_agreement_with_drift_method(self):
        # An interval spanning the seam, and two disjoint intervals.
        sets=[[[horizontal(k-Q(1,5),k+Q(1,5)) for k in range(-1,3)]],
              [[horizontal(k+u,k+u+Q(1,5)) for k in (-1,0,1) for u in (Q(0),Q(1,2))]]]
        for s in sets:
            for x,y in combinations([Q(i,10) for i in range(10)],2):
                marks=[(0,[(a+i,a+i) for i in (-1,0,1)]) for a in (x,y)]
                target=[[((0,l,h),(0,l,h)) for l,h in caps] for _,caps in marks]
                result=loops.solve(s,target)
                other=closed.plan(s,marks)
                self.assertEqual(result is None,other is None)

if __name__=='__main__': unittest.main()
