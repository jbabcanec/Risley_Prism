from fractions import Fraction as Q
from random import Random
from math import sqrt
import json
import unittest
from . import field as m
from research.full18.window_inverse_2026_12_22 import verify as previous


class ContinuousDistances(unittest.TestCase):
    def test_chord_envelope_and_reverse(self):
        # Brute-force all chord crossing pairs. This includes switches at
        # endpoints, repeated points and a stationary model segment.
        rng=Random(1729)
        for k in range(25):
            xy=[(rng.randint(-23,25),rng.randint(-50,75)) for _ in range(21)]
            p=xy[0]
            q=xy[0 if k==0 else 1]
            u,v=q[0]-p[0],q[1]-p[1]
            a=u*u+v*v
            lines=[((x-p[0])*u+(y-p[1])*v,(x-p[0])**2+(y-p[1])**2) for x,y in xy]
            times={Q(0),Q(1)}
            for b,c in lines:
                for s,t in lines:
                    if s!=b:
                        t0=Q(t-c,2*(s-b))
                        if 0<t0<1:
                            times.add(t0)
            far=max(min(a*z*z-2*b*z+c for b,c in lines) for z in times)
            rev=[]
            for b,c in lines:
                f=min(1,max(0,Q(b,a))) if a else 0
                rev.append(a*f*f-2*b*f+c)
            f,r,rms=m._distances([p,q],xy)
            self.assertEqual(f,m._ceil_sqrt(far.numerator,far.denominator))
            self.assertEqual(r,m._ceil_sqrt(max(rev).numerator,max(rev).denominator))
            expected=sqrt(sum(rev)/len(rev))
            self.assertLessEqual(expected,rms)
            self.assertLess(rms-expected,2)

    def test_interior_projection(self):
        points=[(4,3),(0,0),(8,0)]
        self.assertEqual(m._distances([(0,0),(8,0)],points), (4,3,2))
        self.assertEqual(m._distances([(0,0),(8,0)],[(0,0),(8,0)]),(4,0,0))
        path=[(i,2*i) for i in range(-15,15)]
        f,r,rms=m._distances(path,[(0,0),(2,-1)])
        self.assertEqual((f,r),(34,3))

    def test_full_and_open_arc(self):
        # A rational slope and index with exactly rational output radius.
        r=Q(1280,1023)
        x=[0,0,1,0,0,Q(128,1029),0,0,0,1,1,Q(3,2),20,1,0,0,0,0]
        cloud=[(r+3,-7),(3,r-7)]
        for turns,midpoint_radius in [(5,sqrt(2+sqrt(2))),(.25,sqrt(2-sqrt(2)))]:
            x[2]=turns
            d=m.measure(cloud,x,(3,-7))
            lo,hi=d["hausdorff_mm"]
            self.assertLessEqual(lo,float(r)*midpoint_radius)
            self.assertGreaterEqual(hi,float(r)*midpoint_radius)
            self.assertLess(hi-lo,.001)
            self.assertEqual(d["points_to_curve_mm"][0],0)
            self.assertEqual(d["rms_points_mm"][0],0)
            self.assertTrue(m.verify(cloud[::-1]+cloud,x,(3,-7),json.loads(json.dumps(d))))
            self.assertFalse(m.verify(cloud,x,(3,-6),d))
            d["segments"]+=1
            self.assertFalse(m.verify(cloud,x,(3,-7),d))
            y=list(map(Q,d["settings"]))
            z=[(a-3,b+7) for a,b in cloud]
            self.assertIsNotNone(previous.certify(z,Q(hi)+Q('.025'),y,d["duration_s"]))
            self.assertIsNone(previous.certify(z,Q(lo)-Q('.025'),y,d["duration_s"]))

    def test_stationary_rms_and_invalid(self):
        x=[0]*9+[1,1,1,40,3,0,0,0,0]
        p=[(0,0),(3,4),(-4,3)]
        d=m.measure(p,x,tol="0.0001")
        for key,val in zip(("curve_to_points_mm","points_to_curve_mm","rms_points_mm"),
                           (0.,5.,sqrt(50/3))):
            lo,hi=d[key]
            self.assertLessEqual(lo,val)
            self.assertGreaterEqual(hi,val)
        with self.assertRaises(ValueError):
            m.measure([],x)
        with self.assertRaises(ValueError):
            m.measure(p,x[:17])
        with self.assertRaises(ValueError):
            m.measure(p,x,tol=-1)
        x[12]=500
        with self.assertRaises(ValueError):
            m.measure(p,x)
