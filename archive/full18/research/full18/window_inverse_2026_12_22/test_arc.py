"""Independent arithmetic and set-distance checks for signed phase arcs."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import ceil, gcd
from random import Random
import unittest

from research.full18.window_inverse_2026_12_22 import arc


def inner(x,y):
    return sum((s*t for s,t in zip(x,y)), Q(0))


def det(rows):
    if not rows:
        return Q(1)
    return sum((-1)**i*a*det([r[:i]+r[i+1:] for r in rows[1:]])
               for i,a in enumerate(rows[0]))


def volume_squared(b,metric=inner):
    return det([[metric(x,y) for y in b] for x in b])


def gs_squared(b,metric):
    # Gram determinant ratios, independent of the implementation's orthogonalizer.
    v = [volume_squared(b[:j],metric) for j in range(len(b)+1)]
    return [z/y for y,z in zip(v,v[1:])]


def matrix(rows):
    return [tuple(map(Q,row)) for row in rows]


def cells(x,delta):
    """Occupied torus bins of rational samples, including both endpoints."""
    m = ceil(4/delta)
    n = max(1,ceil(4*sum(map(abs,x))/delta))
    return {tuple((j*q.numerator*m//(n*q.denominator))%m for q in x)
            for j in range(n+1)}


class PhaseArcTests(unittest.TestCase):
    def reduced(self,b,metric):
        sq=gs_squared(b,metric)
        for j in range(1,len(b)):
            for i in range(j):
                # Projection on the prefix of length i+1 by Cramer's rule.
                g=[[metric(x,y) for x in b[:i+1]] for y in b[:i+1]]
                rhs=[metric(x,b[j]) for x in b[:i+1]]
                mu=det([row[:-1]+[t] for row,t in zip(g,rhs)])/det(g)
                self.assertLessEqual(abs(mu),Q(1,2))
            self.assertGreaterEqual(sq[j],(Q(3,4)-mu*mu)*sq[j-1])
        return sq

    def test_duality_and_lll(self):
        rng=Random(929011)
        for d in (1,2,3):
            for m in range(1,d+1):
                for _ in range(5):
                    b=matrix([[rng.randint(-11,11) if j<i else int(j==i)
                               for j in range(d)] for i in range(m)])
                    # A shear in the ambient space also exercises proper subspaces.
                    if m<d:
                        b=[row[:-1]+(row[0]*7,) for row in b]
                    v=arc.dual(b)
                    self.assertEqual([[inner(x,y) for x in b] for y in v],
                                     [list(r) for r in arc.identity(m)])
                    self.assertEqual(arc.dual(v),b)
                    self.assertEqual(gs_squared(v[::-1],inner),
                                     [1/z for z in reversed(gs_squared(b,inner))])
                    a=tuple(Q(rng.randint(-10**6,10**6),37) for _ in range(d))
                    def metric(x,y):
                        return inner(x,y)/73+inner(x,a)*inner(a,y)/97
                    for source,other in ((b,v),(v,b)):
                        z=arc.reduce_basis(source,metric)
                        u=[[inner(x,y) for y in other] for x in z]
                        self.assertTrue(all(k.denominator==1 for row in u for k in row))
                        self.assertEqual(abs(det(u)),1)
                        self.reduced(z,metric)

    def checked(self,turns,delta):
        u=tuple(map(Q,turns))
        d=len(u)
        delta=Q(delta)
        p=json.loads(json.dumps(arc.compress(u,delta)))
        self.assertTrue(arc.verify(u,delta,p))
        v=tuple(map(Q,p["replacement"]))
        self.assertEqual(Q(p["cap"]),6*(12/delta)**(d-1))
        self.assertLessEqual(inner(v,v),min(inner(u,u),Q(p["cap"])**2))
        self.assertEqual(p["changed"],v!=u)
        self.assertEqual(p["fast_dimension"]+len(p["cuts"]),d)
        w=(Q(0),)*d
        b=arc.identity(d)
        K=4/delta
        for j in range(d+1):
            a=tuple(x-y for x,y in zip(u,w))
            h2=max(Q(1),4*inner(w,w)/delta**2)
            V2=volume_squared(b)
            self.assertGreaterEqual(V2,1)
            self.assertLessEqual(h2*V2,(12/delta)**(2*j))
            if not b:
                self.assertEqual(w,u)
                break
            self.assertTrue(all(inner(w,row)==0 for row in b))
            def metric(x,y):
                return inner(x,y)/K**2+inner(x,a)*inner(y,a)/(16*h2)
            dual=arc.reduce_basis(arc.dual(b),metric)
            sq=self.reduced(dual,metric)
            if j==len(p["cuts"]):
                self.assertGreater(sq[0],1)
                # Nearest-plane covering via the reversed primal basis.
                self.assertLess(sum(1/(4*z) for z in sq),Q(7,4))
                if v!=u:
                    fast=tuple(x-y for x,y in zip(v,w))
                    self.assertEqual(inner(fast,w),0)
                    for y in dual:
                        if inner(y,y)<=K**2:
                            self.assertGreaterEqual(inner(fast,y)**2,16*h2)
                break
            l=tuple(map(Q,p["cuts"][j]))
            self.assertEqual(l,dual[0])
            self.assertLessEqual(metric(l,l),1)
            w=tuple(x+y*inner(l,a)/inner(l,l) for x,y in zip(w,l))
            b=arc.dual(dual)[1:]
            self.assertTrue(all(inner(l,x)==0 for x in b))
            self.assertTrue(all(t.denominator==1 for row in b for t in row))
            self.assertEqual(volume_squared(b),V2*inner(l,l))
            # All maximal minors have gcd one iff the lattice is saturated.
            minors=[det([[row[k] for k in c] for row in b])
                    for c in combinations(range(d),len(b))]
            self.assertEqual(gcd(*(int(t) for t in minors)),1)
        self.assertEqual(tuple(map(Q,p["slow_projection"])),w)
        return v

    def test_rational_cuts_and_near_resonances(self):
        rng=Random(6831)
        for d in (2,3):
            for delta in (1,Q(3,19),Q(1,10**9),Q(13,10**30)):
                n=10**88
                self.checked((n, -2*n+Q(1,10**70), 5*n-Q(2,7))[:d],delta)
                self.checked(tuple(Q(rng.randint(-n,n),rng.randint(1,509))
                                   for _ in range(d)),delta)
                self.checked((0,-Q(n,29),0)[:d],delta)

    def test_mixed_radix_on_short_dual_vectors(self):
        for b in (matrix([(2,-1,0),(0,1,1)]),arc.identity(3)):
            dual=arc.dual(b)
            K=Q(4)
            h2=Q(12,7)
            x=arc._filler(b,h2,K)
            for coeff in product(range(-9,10),repeat=len(b)):
                y=[sum(k*t for k,t in zip(coeff,col)) for col in zip(*dual)]
                if 0<inner(y,y)<=K*K:
                    self.assertGreaterEqual(inner(x,y)**2,16*h2)

    def test_one_dimension_and_short_arcs(self):
        for delta in (Q(1),Q(1,99991)):
            for u in (0,Q(1,3),-1,Q(-7,3),4,10**65,-10**65):
                v,=self.checked([u],delta)
                if abs(u)<=4:
                    self.assertEqual(v,u)
                else:
                    # Both arcs cover the entire unit circle, exactly.
                    self.assertGreaterEqual(abs(v),1)
            for u in [(0,0,0),(-2,2),("1/7","-5/3","2")]:
                self.assertEqual(self.checked(u,delta),tuple(map(Q,u)))

    def test_independent_bidirectional_torus_cover(self):
        for x,delta in (((83,104),Q(1,3)),((107,137),Q(1,3)),
                        ((65,65,-130),Q(1,9)),((13,73,400),Q(1,2)),
                        ((Q(351,5),Q(-211,3),141),Q(1,5))):
            v=self.checked(x,delta)
            self.assertNotEqual(v,x)
            a,b=cells(x,delta),cells(v,delta)
            m=ceil(4/delta)
            # Continuous-to-sample error <= delta/8. Neighboring bins
            # incur <= 2 sqrt(3)/m, so the sum is strictly below delta.
            for src,dst in ((a,b),(b,a)):
                for point in src-dst:
                    self.assertTrue(any(tuple((j+k)%m for j,k in zip(point,off)) in dst
                                        for off in product((-1,0,1),repeat=len(x))))

    def test_replay_rejects_tampering(self):
        x=(83,104)
        d=Q(1,3)
        p=arc.compress(x,d)
        for field in ("cuts","replacement","slow_projection","turns","cap","delta",
                      "changed","fast_dimension","kind"):
            bad=deepcopy(p)
            bad[field]=None
            self.assertFalse(arc.verify(x,d,bad))
        bad=deepcopy(p)
        bad["cuts"][0][0]="0"
        self.assertFalse(arc.verify(x,d,bad))
        self.assertFalse(arc.verify(x[::-1],d,p))
        self.assertFalse(arc.verify(x,d/2,p))
        self.assertFalse(arc.verify(x,d,dict(p,extra=1)))
        for u,e in (([],1),([1]*4,1),(x,0),(x,-1),(x,Q(13,12))):
            with self.assertRaises(ValueError):
                arc.compress(u,e)


if __name__=="__main__":
    unittest.main()
