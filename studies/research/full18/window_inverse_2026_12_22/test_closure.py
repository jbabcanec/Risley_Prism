"""Rational estimate checks for closure.md, independent of any input patterns."""
from fractions import Fraction as F
from unittest import TestCase
from research.full18.realizability_2026_12_22.engine.bounds import (
    Rays, arithmetic, in_prior,
)


class Closure(TestCase):
    def test_rational_pair(self):
        t,s=F(1,40),F(1,20)
        p,z=(2*t/(1+t*t),(1-t*t)/(1+t*t))
        q,Z=(2*s/(1+s*s),(1-s*s)/(1+s*s))
        n=F(3,2)
        N,H=(3+p*p/3)/2,(3-p*p/3)/2
        r,u=p/(n-z),(q-p)/(H-Z)
        self.assertEqual(N*N-p*p,H*H)
        self.assertTrue(0<r<F(1,10) and 0<u<F(1,10))
        self.assertTrue(1<n<=F("1.55") and 1<N<=F("1.55"))
        self.assertTrue(z-r*p>0 and Z-u*q>0)
        self.assertTrue(10*p/z<F(".51"))
        E=10*p/z+(3+u*(10*p/z))*p/(H-u*p)
        R=E+(10-u*E+3+50)*q/Z
        x=tuple(map(F,[0,0,0,r,u,0,0,0,0,n,N,1,50,10,0,0,0,0]))
        a=arithmetic(112)
        ray=Rays([(v,v) for v in x],"december",a)
        self.assertTrue(in_prior(x,"december",a))
        X,Y=ray.trace(ray.orientations(F(0),F(0)),strict=True)
        self.assertTrue(X.l<=a.S*R<=X.h and Y.l<=0<=Y.h)
        self.assertLess(X.h-X.l,1<<20)
        ray.trace(iter([(a.full,a.full)]*3),strict=True)

    def test_width_trial(self):
        a=arithmetic(104)
        x=tuple(map(F,[0,0,0,".3249",".3249",0,0,0,0,"1.55","1.55",1,200,15,0,0,0,0]))
        self.assertTrue(in_prior(x,"december",a))
        ray=Rays([(v,v) for v in x],"december",a)
        X,Y=ray.trace(ray.orientations(F(0),F(0)),strict=True)
        self.assertTrue(X.l>a.S*F("93.60") and Y.l<=0<=Y.h)

    def test_angular_uniform(self):
        U,N=F(".325"),F("1.55")
        self.assertLess(5*(1-U**2)**2,4)
        t=F(22,7*90)
        beam=t/(1-t*t/2)
        self.assertLess(2*beam**2,F(".05")**2)
        self.assertLess(2*(5+6*beam)**2,F("7.37")**2)
        for q,z,inc,S,K,qo,zo,B in [
            tuple(map(F,(".05",".998",".981",".893","1.051",".238",".971",".188"))),
            tuple(map(F,(".238",".971",".893",".750","1.157",".445",".895",".207"))),
        ]:
            self.assertLess(q*q+z*z,1)
            self.assertLess(qo*qo+zo*zo,1)
            for n in (F(1),N):
                rhs=(n+1+(1+U**2)*K*K*(n-1))/(2*K)+U*q
                self.assertTrue(rhs>0 and n*n-q*q>rhs*rhs)
            self.assertLess(U*K*(N-1),B)
            self.assertLess(q+U*K*(N-1),qo)
            self.assertLess(K*(N-1),z)
            self.assertGreater(z-U*q,inc)
            self.assertGreater(zo-U*qo,S)
        self.assertLess(F(".05")/F(".998"),F(".051"))
        self.assertLess(F(".238")/F(".971"),F(".246"))
        self.assertLess(F(".445")/F(".895"),F(".498"))

    def test_support(self):
        q=F(".05")
        self.assertLess(F(".188")/F(".971")+q*(1/F(".971")-1),F(".196"))
        self.assertLess(q*(1/F(".895")-1),F(".006"))
        self.assertLess(F(".395")/F(".895")+q*(1/F(".895")-1),F(".448"))
        self.assertGreater(F("187.20")-2*239*F(".448")*F(".0002"),F("187.15"))
        self.assertLess(2*239*F(".196"),F("187.15"))
        self.assertGreater(F("187.15")/239-F(".448"),F(".335"))
        self.assertGreater(F(".895")*(F(".335")-F(".006")),F(".2944"))
        self.assertGreater(F(".2944")-F(".207")-q,F(".037"))
        self.assertGreater(F(".2944")-F(".188"),F(".106"))
        self.assertLess(F(".188")**2+F(".207")**2,F(".28")**2)
        self.assertGreater((F("187.15")-18*F(".196")-203*F(".448"))/221,F(".419"))
        self.assertGreater(F(".895")*(F(".419")-F(".006"))-F(".207")-q,F(".112"))

    def test_clearance(self):
        U=F(".325")
        self.assertLess(U*(F("7.37")+36*F(".05")/F(".971")),3)
        self.assertLess(F("7.37")+18*F(".051"),F("8.3"))
        self.assertLess(F("7.37")+36*F(".246"),F("16.23"))
        self.assertLess(F("8.3")+(3+U*F("8.3"))*F(".05")/F(".981"),F("8.6"))
        self.assertLess(F("16.23")+(3+U*F("16.23"))*F(".238")/F(".893"),F("18.5"))
        c=U/(1-U*F(".051"))*F(".579")/F(".971")*(U+F(".051"))
        d=U/(1-U*F(".246"))*F(".637")/F(".895")*(U+F(".246"))
        self.assertLess(F(".051")*c,F(".004"))
        self.assertLess(U*F(".492")/(1-U*F(".246")),1)
        self.assertGreater(F(".037")+F(".284")-F(".246")*d,0)
        self.assertGreater(2*F(".037")-F(".492")*d,0)
        self.assertGreater(-F(".051")+F(".112")-F(".004")-F(".301")*d,0)

    def test_rank(self):
        U=F(".325")
        self.assertGreater(2/(2+U*(F(".238")+F(".445"))),F(".899"))
        self.assertGreater(F(".087")*F(".899")/F("1.051"),F(".073"))
        self.assertGreater(F(".106")*F(".899")/F("1.157"),F(".080"))
        self.assertLess(U*F(".05")/F(".893"),F(".019"))
        self.assertLess(U*F(".05")/F(".893")+F(".207")/F(".750")*F(".571")*F("1.019"),F(".18"))
        self.assertLess(U*F(".238")/F(".750"),F(".104"))
        self.assertLess(F(".18")**2+F(".104")**2,F(".21")**2)
        self.assertLess(U*F("8.6")*F(".05")/F(".981"),F(".143"))
        self.assertLess(U*F("8.6")/(1-U*F(".051")),F("2.85"))
        self.assertLess((F(".143")+F("2.85")*F(".246"))/F(".073")
                        +36*F(".971")**(-3)*F("1.019"),53)
        self.assertLess((1+F(".238")*U/F(".893"))*53+
                        (3+U*F("16.23"))/F(".893")*
                        (1+F(".238")*F(".571")/F(".893"))*F("1.019"),70)
        self.assertLess((1+U*F(".498"))*70,82)
        self.assertLess(U*F("18.5")/F(".080")*
                        ((1+U*F(".498"))*F(".238")/F(".893")+F(".498")),62)
        self.assertGreater((F(".79")*(200-U*F("18.5")))**2,82**2+62**2)
