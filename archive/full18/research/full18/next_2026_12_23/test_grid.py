"""Small-grid independent decision by explicit search with label memory."""
import unittest
from itertools import product
from unittest.mock import patch
from collections import deque
import numpy as np
if __package__:
    from . import grid
else:
    import grid

def brute(z,p,r):
    n,b,_=z.shape
    bits={(i,j):sum(1<<k for k,xy in enumerate(p) if
                    sum((int(x)-int(y))**2 for x,y in zip(z[i,j],xy))<=r*r)
          for i in range(n) for j in range(b)}
    for start in range(b):
        if not bits[0,start]: continue
        q=deque([(0,start,bits[0,start])])
        done=set(q)
        while q:
            i,j,mask=q.popleft()
            t=(i+1)%n
            for v in range(max(0,j-1),min(j+2,b)):
                if not bits[t,v]: continue
                m=mask | bits[t,v]
                if t==0 and v==start and m==(1<<len(p))-1: return True
                if (t,v,m) not in done:
                    q.append((t,v,m))
                    done.add((t,v,m))
    return False

class Grid(unittest.TestCase):
    def check(self,z,p,r):
        z=np.asarray(z,np.int64)
        p=np.asarray(p,np.int64)
        expected=brute(z,p,r)
        witness=grid.decide(z,p,r)
        self.assertEqual(witness is not None,expected)
        if witness is None: return
        g,cc,hits=witness
        walk=grid.route(witness)
        n,w,_=z.shape
        self.assertGreater(len(walk),1)
        self.assertEqual(walk[0],walk[-1])
        self.assertTrue(set(hits)<=set(walk))
        for a,b in zip(walk,walk[1:]):
            self.assertEqual((a//w+1)%n,b//w)
            self.assertLessEqual(abs(a%w-b%w),1)
            self.assertTrue(g[a,b])

    def test_exhaustive(self):
        for vals in product((0,1,2),repeat=6):
            self.check(np.array([(a,0) for a in vals]).reshape(2,3,2),[(0,0),(2,0)],0)

    def test_contact_and_islands(self):
        self.check([[(3,4)]],[(0,0),(6,8)],5)
        self.check([[(3,4)]],[(0,0),(6,8)],4)
        self.check([[(0,0),(10,0),(20,0)]]*2,[(0,0),(20,0)],0)
        self.check([[(-10**9,10**9)]],[(10**9,-10**9)],3*10**9)

    def test_invalid_proposals(self):
        class BadTree:
            def __init__(self,b): pass
            def query(self,a): return None,np.zeros(len(a),dtype=np.int64)
        with patch.object(grid,'cKDTree',BadTree):
            self.check([[(0,0),(3,4)],[(3,4),(0,0)]],[(0,0),(3,4)],0)
            self.check([[(0,0),(3,4)],[(3,4),(0,0)]],[(0,0),(3,4),(7,1)],2)

if __name__=='__main__': unittest.main()
