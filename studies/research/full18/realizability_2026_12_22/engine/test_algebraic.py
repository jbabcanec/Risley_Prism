"""Tests of contact, exact phase arcs and the independent graph verifier."""
from copy import deepcopy
from fractions import Fraction as Q
from math import comb
import unittest

from . import algebraic as A
from .problem import Problem


class AlgebraicTests(unittest.TestCase):
    def test_exact_orbit(self):
        x,y=Q(164),Q(0)
        pts=[]
        for _ in range(200):
            pts.append((x,y))
            x,y=(3*x-4*y)/5,(4*x+3*y)/5
        p=Problem(pts,0,times=[Q(i-9,20) for i in range(len(pts))])
        r=A.decide(p)
        self.assertEqual(r["status"],"YES")
        self.assertEqual(r["certificate"]["rotation"],["3/5","4/5"])
        self.assertTrue(A.verify(p,r))
        bad=deepcopy(r)
        bad["certificate"]["step_s"]="0"
        self.assertFalse(A.verify(p,bad))
        self.assertGreater(A.disk_radius_lower(),Q("164.5656"))
        self.assertIsNone(A.orbit(Problem(pts,0,times=[Q(i,100) for i in range(len(pts))])))
        self.assertIsNone(A.orbit(Problem([(165,0)],0,times=[0])))
        self.assertTrue(A.verify(p,A.orbit(p)))
        pts[-1]=(pts[-1][0],pts[-1][1]+Q(1,10**60))
        changed=Problem(pts,0,times=p.times)
        self.assertIsNone(A.orbit(changed))
        self.assertFalse(A.verify(changed,r))

    def test_clock_endpoints(self):
        pairs=[(10,0),(0,10),(-10,0)]
        p=Problem(pairs,0,times=[0,Q(1,14),Q(1,7)])
        self.assertTrue(A.verify(p,A.orbit(p)))
        self.assertIsNone(A.orbit(Problem(pairs,0,times=[0,Q(1,14)-Q(1,10**40),Q(1,7)])))
        for p in (Problem(pairs,0,mode="grid"),Problem(pairs,0,mode="grid",deadline="1/7"),
                  Problem(pairs,0,times=[0,Q(-1,14),Q(-1,7)]),
                  Problem([(10,0),(-10,0)],0,times=[0,Q(1,7)])):
            self.assertTrue(A.verify(p,A.orbit(p)))
        p=Problem(pairs,0,mode="grid",deadline=0)
        r=A.decide(p)
        self.assertEqual(r["status"],"NO")
        self.assertTrue(A.verify(p,r))

    def test_graph_yes(self):
        # Independently supplied rational chart. One active wedge makes an
        # exact circle. A different centered scanner from the IVT certificate.
        p=Problem([(10,0),(6,8)],0,times=[0,".05"])
        graph=A.build_graph(p)
        x=dict(v3=Q(1,2),ux3=Q(16,81),n1=1,n2=1,n3=Q(3,2),g=5,d=Q(399,4),
               r3_square=Q(16,81)**2,incident_z=1,first_glass_h=1,
               s1_standard_re=1,s2_standard_re=1,s3_standard_re=Q(3,5),s3_standard_im=Q(4,5),
               k1_j3_oriented_re=Q(16,81)*Q(3,5),k1_j3_oriented_im=Q(16,81)*Q(4,5))
        for label,n,t,names in (("speed_step",20,Q(".61"),["v1","v2","v3"]),
                                ("beam",45,Q(".03"),["tx","ty"])):
            prefix=f"limit_{label}_"
            for name in names:
                x[prefix+name+"_squared"]=x.get(name,0)**2
                x[prefix+name+"_max"]=t*t
            for k in range(1,n//2):
                x[prefix+f"h{k}"]=sum((-1)**i*comb(n,2*i)*t**(2*(i-k))
                                        for i in range(k,n//2+1))
        for j,(a,b) in enumerate(p.points):
            k=f"k{j}_"
            x[k+"x"],x[k+"y"]=a,b
            for i in (1,2):
                x[k+f"j{i}_z"]=1
                x[k+f"j{i}_glass"]=3
                x[k+f"j{i}_air"]=5
            x[k+"j2_h"]=1
            x[k+"j3_h"]=Q(3,2)
            x[k+"j3_z"]=Q(399,401)
            x[k+"j3_out_re"]=4*a/401
            x[k+"j3_out_im"]=4*b/401
            x[k+"j3_glass"]=2
            x[k+"j3_air"]=Q(401,4)
        proof=dict(kind="primitive_element_v1",polynomial=[0,1],interval=[-1,1],
                   coordinates={k:[str(v)] for k,v in x.items()})
        cert=A._answer(p,"YES",proof)
        self.assertEqual(len(graph.native),18)
        self.assertTrue(A.verify(p,cert))
        for name,wrong in (("k1_j3_air","0"),("k1_x","7"),("s3_standard_re","1"),
                           ("k0_j3_glass","-2"),("limit_beam_tx_max","0")):
            fake=deepcopy(cert)
            fake["certificate"]["coordinates"][name]=[wrong]
            self.assertFalse(A.verify(p,fake))
        # Nonstandard clock link and negative times use extra principal gates.
        g=A.build_graph(Problem([(0,0)]*3,0,times=["-1/60",0,"1/40"]))
        self.assertEqual(g.denominator,120)
        self.assertIn("s3_principal_2",g.labels)

    def test_graph_no(self):
        p=Problem([(6,8),(0,10)],Q(3)-Q(1,10**40),times=[0,0])
        r=A.decide(p,2)
        self.assertEqual(r["status"],"NO")
        self.assertTrue(A.verify(p,r))
        touching=Problem(p.points,3,times=p.times)
        self.assertFalse(A.verify(touching,r))
        rr=A.decide(touching)
        self.assertEqual(rr["status"],"YES")
        self.assertEqual(rr["certificate"]["point"],["3","7"])
        self.assertTrue(A.verify(touching,rr))
        bad=deepcopy(r)
        bad["certificate"]["multipliers"][0][1]="0"
        self.assertFalse(A.verify(p,bad))
        bad["certificate"]["multipliers"]=[["fake"]]
        self.assertFalse(A.verify(p,bad))
        for item in ({},None,{"status":"NO","problem_sha256":p.stamp,"certificate":[]},
                     dict(r,status="YES"),dict(r,certificate=None)):
            self.assertFalse(A.verify(p,item))

    def test_scope_and_budget(self):
        with self.assertRaises(ValueError):
            A.decide(Problem([(1,1)],1))
        with self.assertRaises(ValueError):
            A.decide(Problem([(1,1)],1,times=[0],prior="october"))
        p=Problem([(10,0),(9,0)],0,times=[0,Q(1,20)])
        r=A.decide(p,0)
        self.assertEqual(r["status"],"UNKNOWN")
        self.assertFalse(A.verify(p,r))
        p=Problem([],0,times=[])
        self.assertTrue(A.verify(p,A.decide(p)))


if __name__=="__main__":
    unittest.main()
