from itertools import combinations
from random import Random
import unittest
import support as sp

def brute(M,h,edges,hits):
    for n in range(1,len(edges)+1):
        for ids in combinations(range(len(edges)),n):
            c=sp.flow.solve(M,h,[edges[i] for i in ids])
            if c and sp.verify(M,h,edges,hits,(ids,c)):return True
    return False

class Tests(unittest.TestCase):
    def test_disconnected_drift(self):
        # At M=1 the +/-1 steps cycle in opposite directions on two
        # disjoint horizontal rows. Their drifts cancel in a global LP.
        # The one-way bridge is unusable. No common Euler tour exists.
        edges=[((a,0),(6,5)) for a in range(5)]+[((a,1),(4,5)) for a in range(5)]
        edges.append(((0,0),(5,6)))
        self.assertIsNone(sp.solve(1,(1,1),edges,[]))
        edges.append(((0,1),(5,4)))
        hits=[{(4,1)},{(3,0)}]
        self.assertTrue(sp.verify(1,(1,1),edges,hits,sp.solve(1,(1,1),edges,hits)))

    def test_random_exhaustive(self):
        rng=Random(7101)
        for _ in range(100):
            edges=[((rng.randrange(5),),(rng.randrange(4,7),)) for i in range(rng.randrange(1,8))]
            hits=[{(rng.randrange(5),) for _ in range(2)} for j in range(rng.randrange(3))]
            result=sp.solve(1,(1,),edges,hits)
            self.assertEqual(result is not None,brute(1,(1,),edges,hits))
            if result:self.assertTrue(sp.verify(1,(1,),edges,hits,result))

    def test_prune(self):
        M,h=2,(-1,)
        edges=[((j,),(-5,)) for j in range(10)]+[((1,),(-4,))]
        answer=sp.solve(M,h,edges,[{(1,)},{(6,)}])
        self.assertTrue(sp.verify(M,h,edges,[{(1,)},{(6,)}],answer))
        self.assertFalse(sp.verify(M,h,edges,[{(1,)},{(4,)}],answer))
        self.assertIsNone(sp.solve(M,h,edges,[{(1,)},{(2,)}]))

if __name__=='__main__':
    unittest.main()
