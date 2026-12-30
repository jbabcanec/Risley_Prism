"""Arithmetic regression tests for the exact geometric inverse."""
from fractions import Fraction as Q
from itertools import combinations
import math
import unittest
from . import jets, jets_rank as rank, jets_rates as solve


class Geometry(unittest.TestCase):
    def test_minors(self):
        expected = {
            (1,):(11,234844), (2,):(10,783419), (3,):(9,936061),
            (1,2):(15,910747), (1,3):(15,24866), (2,3):(14,141206),
            (1,2,3):(18,146991)
        }
        actual = {s:(k,det) for s,k,det,_ in rank.report()}
        self.assertEqual(actual,expected)

    def test_cross_check_dual_series(self):
        # Independent quotient and radical arithmetic over Q vs the modular
        # implementation. X' is the normal derivative for camera shift cy.
        for k in (1,2,3):
            for slots in combinations((1,2,3),k):
                p,roots,anchor = rank.witness(slots)
                p = {name:p.get(name,Q(0)) for name in jets.PARAMETERS}
                x,y = jets._rays(p,5)
                self.assertEqual((x.c[0],y.c[0]),anchor)
                names,mat = rank.normal_matrix(slots,5)
                for i,row in enumerate(mat,1):
                    self.assertEqual(row[names.index("cy")],rank._field(i*x.c[i]))
                    self.assertEqual(row[names.index("cx")],rank._field(-i*y.c[i]))
                # Rate scale and a common anchor advance leave graph unchanged.
                for row in mat:
                    a,b = Q(0),Q(0)
                    for j in slots:
                        t = str(j)
                        w = p["w"+t]
                        a += w*row[names.index("w"+t)]
                        b += w*(p["a"+t]*row[names.index("b"+t)]
                                -p["b"+t]*row[names.index("a"+t)])
                    self.assertEqual((rank._field(a),rank._field(b)),(0,0))

    def test_rate_inverse(self):
        for k in (1,2,3):
            for slots in combinations((1,2,3),k):
                p,roots,anchor = rank.witness(slots)
                a,u,c = jets.graph(p,3)
                static = {key:val for key,val in p.items() if key[0]!="w"}
                d = solve.rates(static,c[:1 if k<3 else 3])
                self.assertEqual((a,d["status"]),(anchor,"POINT"))
                self.assertEqual(d["origin"],tuple(p[key]/u for key in d["slots"]))
                self.assertEqual(solve.rates(static,(*c,c[-1]+1))["status"],"EMPTY")
                if k==3:
                    self.assertEqual(solve.rates(static,c[:1])["status"],"AFFINE")
                    roots = solve.rates(static,c[:2])
                    self.assertEqual(roots["status"],"ROOTS")
                    self.assertEqual(roots["real_count"],2)
                    self.assertEqual(len(roots["polynomial"]),3)
                    i = next(i for i,z in enumerate(roots["basis"][0]) if z)
                    t = (d["origin"][i]-roots["origin"][i])/roots["basis"][0][i]
                    self.assertEqual(sum(x*t**j for j,x in enumerate(roots["polynomial"])),0)

    def test_exact_reversal_and_tilt(self):
        p = rank.witness((1,2,3))[0]
        for axis in (0,1):
            a,u,c = jets.graph(p,5,axis)
            q = {key:v*Q(-17,31) if key[0]=="w" else v for key,v in p.items()}
            aa,v,d = jets.graph(q,5,axis)
            self.assertEqual((a,u*Q(-17,31),c),(aa,v,d))
            self.assertEqual(solve.rates(q,c[:3],axis)["status"],"POINT")

    def test_known_circle(self):
        p = dict(d=40,g=3,n1=1,n2=1,n3=Q(3,2),w3=1,b3=Q(40,501))
        R = Q(4000,2499)
        a,d,c = jets.graph(p,6)
        self.assertEqual(a,(0,R))
        self.assertEqual(c,(0,-1/(2*R),0,-1/(8*R**3),0,-1/(16*R**5)))
        self.assertEqual(solve.rates(p,c,axis=1)["status"],"EMPTY")
        with self.assertRaises(ValueError):
            jets.graph(p,6,axis=1)

    def test_singular_phase_map(self):
        p = dict(d=40,g=9)
        q = Q(0)
        for j in range(1,4):
            k = str(j)
            H = (3-q*q/3)/2
            p["n"+k] = 3-H
            r,_,z = rank._stereo(Q(j,48),0)
            p["a"+k] = (r-q)/(H-z)
            p["w"+k] = Q(j)
            q = r
        _,v,c = jets.graph(p,2,axis=1)
        self.assertEqual(c[0],0)
        result = solve.rates(p,c,axis=1)
        self.assertEqual(result["status"],"BIVARIATE")
        self.assertEqual(len(result["basis"]),2)
        s,t = (p[name]/v for name in result["slots"][1:])
        for row in result["residuals"]:
            self.assertEqual(sum(w*s**i*t**j for (i,j),w in row.items()),0)
        self.assertIn("(check-sat)",solve.residual_smt(result))
        try:
            import sympy as sp
        except ImportError:
            return
        point = solve.decide_bivariate(result)
        self.assertIsNotNone(point)
        _,s,t = point
        for row in result["residuals"]:
            val = sum(sp.Rational(w)*s**i*t**j for (i,j),w in row.items())
            self.assertTrue(sp.minimal_polynomial(val,sp.Symbol("x"))==sp.Symbol("x"))
        q = dict(status="BIVARIATE",origin=(0,0),basis=((1,0),(0,1)))
        q["residuals"] = ({(2,0):1,(0,0):-2},{(0,2):1,(0,0):-3})
        s,t = solve.decide_bivariate(q)
        self.assertTrue((s**2-2).equals(0) and (t**2-3).equals(0))
        q["residuals"] = ({(2,0):1,(0,2):1,(0,0):1},)
        self.assertIsNone(solve.decide_bivariate(q))

    def test_real_root_count(self):
        for p,count in [((1,),0), ((1,0,1),0), ((0,0,1),1), ((-1,0,1),2),
                        ((1,-2,1),1), ((0,0,-1,0,1),3)]:
            self.assertEqual(solve._real_count(tuple(map(Q,p))),count)

    def test_compiler(self):
        for k in range(1,4):
            text = jets.compile_graph(["3/5","-5/3",0],k,model=True)
            self.assertEqual(text.count("("),text.count(")"))
            self.assertIn("(set-logic QF_NRA)",text)
            self.assertIn("(check-sat)",text)
            self.assertNotIn("sin",text)
            self.assertNotIn("cos",text)
            self.assertIn("(get-value",text)
        self.assertEqual(jets._expr(Q(1,10**5000)),"(/ 1 1"+"0"*5000+")")

    def test_prior(self):
        p = rank.witness((1,2,3))[0]
        for q in (dict(tx=Q(35,1000)),dict(d=0),dict(g=20),dict(a2=Q(1)),dict(n3=1)):
            with self.assertRaises(ValueError):
                solve.rates(dict(p,**q),[0])

    def test_optional_source_parity(self):
        try:
            from research.full18.realizability_2026_12_22.engine import fit
            import numpy as np
        except ImportError:
            self.skipTest("NumPy/SciPy unavailable")
        for k in (1,2,3):
            p = rank.witness(tuple(range(1,k+1)))[0]
            anchor,u,c = jets.graph(p,4,exact=False)
            x = np.zeros(18)
            for i in range(3):
                t = str(i+1)
                a,b = p.get("a"+t,0),p.get("b"+t,0)
                x[i] = p.get("w"+t,0)/math.tau
                x[3+i] = math.hypot(a,b)
                x[6+i] = math.atan2(b,a)/math.tau
                x[9+i] = p["n"+t]
            x[12:] = [p[name] for name in ("d","g","tx","ty","bx","by")]
            pts = fit.forward(x,np.array([0.,.0001,-.0001]))
            self.assertLess(np.max(abs(pts[0]-anchor)),1.e-12)
            for a,b in pts:
                y = anchor[1]+sum(d*(a-anchor[0])**j for j,d in enumerate(c,1))
                self.assertLess(abs(b-y),1.e-11)
