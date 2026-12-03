"""Algebraic controls for the global equal-wedge tracking theorems."""
from fractions import Fraction as Q
from itertools import product
from math import acos, atan2, cos, hypot, pi, sin, sqrt
from unittest import TestCase, main

import planar_tracking as p


class PlanarChecks(TestCase):
    def test_support_factorization(self):
        # This is an exact polynomial identity on independent rational grids.
        # Degree two in r squared expands to degree four, degree three in x.
        for r,x in product(map(Q,range(6)),map(Q,range(5))):
            lhs=(4-x)*(x+1-r*r)**2-4*x*(4-(1+r)**2)
            rhs=((1+r)**2-x)*(x*x+(4-x)*(1-r)**2)
            self.assertEqual(lhs,rhs)

    def test_sharp_cases_and_online_rate(self):
        for r in [.01,.25,.5,.78,.99]:
            beta=acos((1+r)/2)
            q=(0,pi+beta,pi-beta)
            limit=p.triple_all_configurations_speed(1,r,1)
            for i in range(73):
                d=(limit*cos(i/11),limit*sin(i/11))
                dq=p.inner_rates(q,d,1,1)
                self.assertLessEqual(max(map(abs,dq)),1+1e-12)
                self.assertAlmostEqual(-sum(sin(t)*v for t,v in zip(q,dq)),d[0],places=11)
                self.assertAlmostEqual(sum(cos(t)*v for t,v in zip(q,dq)),d[1],places=11)
            with self.assertRaises(ValueError):
                p.inner_rates(q,(limit+1e-5,0.),1,1)
        self.assertEqual(p.triple_all_configurations_speed(1,2,1),0)

    def test_director_residual(self):
        for angle in [j*pi/9 for j in range(-9,10)]:
            side,offset=p.enter_director(angle,0)
            self.assertLessEqual(abs(offset),2*pi/3+1e-12)
            start=p.rate_limited_director(angle,.25,side,offset)
            self.assertAlmostEqual(cos(start),1)
            self.assertAlmostEqual(sin(start),0)
            for r,step in product((.2,.3,.499,.5,.9,1,1.5,1.99,2),(-.4,.3)):
                psi=p.rate_limited_director(angle+step,r,side,offset)
                z=(r*cos(angle+step),r*sin(angle+step))
                s=hypot(z[0]-cos(psi),z[1]-sin(psi))
                self.assertLessEqual(.5-1e-12,s)
                self.assertLessEqual(s,sqrt(3)+1e-12)
                q=p.pair_residual_angles(z,psi)
                self.assertAlmostEqual(sum(map(cos,q)),z[0],places=12)
                self.assertAlmostEqual(sum(map(sin,q)),z[1],places=12)

    def test_budget_constants(self):
        L=p.FULL_DISK_RATE_COST
        self.assertLess(L,27.64)
        self.assertGreater(p.full_disk_policy_speed(1,1),.036)
        for eps,rate,accel in ((.005,1,600),(.02,1,1),(.1,4,5)):
            v=p.full_disk_smoothed_speed(1,rate,accel,eps)
            tau=2*L*v/accel
            self.assertLessEqual(L*v,rate+1e-12)
            self.assertLessEqual(3*L*v*tau/2,eps+1e-12)
        lo,hi=3/8,sqrt(3)+1/8
        self.assertLess(max(2/(s*sqrt(4-s*s)) for s in (lo,hi)),2.72)
        self.assertLess(1/lo**2+max(1/(lo*sqrt(4-hi*hi)),hi/(4-hi*hi)**1.5),12)
        k=4+8*pi/3
        self.assertLess(2.72*(1+k),37)
        self.assertLess(2.72*9*k*k+12*(1+k)**2,5950)


if __name__=="__main__":
    main()
