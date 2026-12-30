from fractions import Fraction as Q
from itertools import product
import unittest
from . import contacts as c


O, A, B = (0,0,0), (0,1,0), (0,0,1)


class ContactLifts(unittest.TestCase):
    def test_single_contact(self):
        for f in (c.strip, c.torus):
            self.assertEqual(f([])["status"],"FAMILY")
            self.assertEqual(f([(A,B)])["status"],"FAMILY")
            with self.assertRaises(ValueError):
                f([(A,(1,2))])

    def test_strip_does_not_wrap_slow(self):
        p=[(O,O),((Q(1,4),0,0),A),((Q(3,4),0,0),(0,-1,0))]
        self.assertEqual(c.strip(p)["status"],"INCOMPATIBLE")
        self.assertEqual(c.torus(p)["status"],"FAMILY")
        self.assertEqual(c.strip([(A,O),(A,B)])["status"],"INCOMPATIBLE")
        self.assertEqual(c.strip([(A,O),(A,(1,0,0))])["status"],"FAMILY")

    def test_family_with_nonunit_steps(self):
        pts=[(O,O),((0,2,0),(1,0,2)),((0,3,0),(-4,0,3))]
        for f in (c.torus,c.strip):
            self.assertEqual(f(pts)["status"],"FAMILY")
        ans=c.strip(pts)
        self.assertEqual(ans["multiples"],(2,3))
        self.assertEqual(ans["step"],A)
        self.assertEqual(ans["rise"][0][1:],B[1:])
        self.assertEqual(c.torus(pts)["times"],(2,3))
        pts[-1]=((0,3,0),(Q(1,4),0,3))
        self.assertEqual(c.strip(pts)["status"],"INCOMPATIBLE")
        self.assertEqual(c.torus(pts)["status"],"INCOMPATIBLE")

    def test_unique_direction(self):
        pts=[(O,O),(A,(2,Q(-3,2),0)),(B,(-1,0,Q(-3,2)))]
        self.assertEqual(c.strip(pts),dict(status="DIRECTION",slopes=(Q(-3,2),)))
        self.assertEqual(c.torus(pts)["direction"],(2,-3))
        pts[-1]=(B,(Q(1,4),0,Q(-3,2)))
        self.assertEqual(c.strip(pts)["status"],"INCOMPATIBLE")
        self.assertEqual(c.torus(pts)["status"],"INCOMPATIBLE")
        self.assertEqual(c.torus([(O,O),(O,A),(O,B)])["direction"],(0,1))
        self.assertEqual(c.torus([(O,O),(O,A),(B,O)])["status"],"INCOMPATIBLE")

    def test_alignment_obstruction(self):
        # closure.md section 4. All forced contacts lie on the diagonal.
        # All other directions fail. The diagonal misses the interior.
        half=(Q(1,2),0,0)
        p=[(O,O),(half,half),(A,A)]
        self.assertEqual(c.torus(p)["direction"],(1,1))

    def test_torsion_composite_orders(self):
        # Compare every 2 by 2 residue matrix with brute force, including
        # matrices whose determinants vanish but which need two generators.
        for d in (1,2,3,4,5,6,8):
            grid=range(d)
            allowed={(a*u%d,a*v%d,b*u%d,b*v%d)
                     for a,b,u,v in product(grid,repeat=4)}
            for a,b,r,s in product(grid,repeat=4):
                pts=[((0,),(0,)),((Q(a,d),),(Q(r,d),)),((Q(b,d),),(Q(s,d),))]
                ans=c.torus(pts)
                self.assertEqual(ans["status"]=="FAMILY",(a,b,r,s) in allowed)
                if ans["status"]=="FAMILY":
                    for p,t in zip(pts[1:],ans["times"]):
                        for val,end in zip(p,ans["velocity"]):
                            self.assertEqual((val[0]-t*end[0])%1,0)

    def test_bezout(self):
        for v in [(0,-9,0,10),(15,10,-6),(-1,),(-2,-3,0,8)]:
            self.assertEqual(sum(a*b for a,b in zip(c._bezout(v),v)),1)

    def test_three_motors(self):
        p=[(O,O,O),(A,(0,2,0),(1,-3,0)),(B,(0,0,2),(0,0,-3))]
        self.assertEqual(c.torus(p)["direction"],(1,2,-3))
        self.assertEqual(c.strip(p)["slopes"],(2,-3))
        p[-1]=(B,(0,0,2),(0,0,-4))
        self.assertEqual(c.torus(p)["status"],"INCOMPATIBLE")
        self.assertEqual(c.strip(p)["status"],"INCOMPATIBLE")
        p=[(O,O,O),(A,B,A),((0,-2,0),(0,0,-2),(3,-2,0))]
        self.assertEqual(c.torus(p)["times"],(1,-2))
        self.assertEqual(c.strip(p)["multiples"],(1,-2))
        for d in (2,3,4):
            grid=range(d)
            allowed={tuple(x*t%d for x in (a,b,c0) for t in (u,v))
                     for a,b,c0,u,v in product(grid,repeat=5)}
            for mat in product(grid,repeat=6):
                pts=[((0,),)*3]+[tuple((Q(z,d),) for z in mat[i::2]) for i in (0,1)]
                self.assertEqual(c.torus(pts)["status"]=="FAMILY",mat in allowed)
