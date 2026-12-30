"""Static image endpoints, radial inverse, disk covering and branch overlap."""
from fractions import Fraction as Q
from itertools import combinations
import unittest

from optical_tracking import CTX,ONE,ZERO,MOUNTS,rotate,trace,triple_section
from radial_optics import (fixed_first_disk,full_triple_field,global_forward,gram_radius2,pair_field,
                           ring_certificate,shape)
from optical_tracking import Jet


class RadialTests(unittest.TestCase):
    def test_all_pair_fields(self):
        for active in combinations(range(3),2):
            f = pair_field(active)
            self.assertGreater(f["slope"],30)
            self.assertGreater(f["inner"][0],Q(35,100))
            self.assertLess(f["outer"][1],Q(949,100))
            for p in (Q(-5),Q(-2,3),Q(1,8),Q(3),Q(13)):
                poses=[(ONE,ZERO)]*3
                poses[active[1]]=rotate(p,0,0)
                (x,y),_=trace(poses,active)
                r=(x*x+y*y).sqrt()
                self.assertGreaterEqual(r.lower,f["inner"][0])
                self.assertLessEqual(r.upper,f["outer"][1])

    def test_whole_annular_section_and_overlap(self):
        r=ring_certificate()
        self.assertLess(r["inner"],Q(22,100))
        self.assertGreater(r["outer"],Q(991,100))
        self.assertLess(r["first"],Q(4699,1000))
        self.assertLess(r["second"],Q(32480,1000))
        (x,y),_=shape(Q(7,100),0)
        self.assertGreater((x.v*x.v+y.v*y.v).sqrt().lower,Q(1,2))
        self.assertLess(r["bearing_first"],Q(588,1000))

    def test_triple_gram_cube_and_pointwise_parity(self):
        radius,slopes=full_triple_field()
        self.assertGreater(min(slopes),37)
        self.assertGreater(radius[0],Q(13761252,10**6))
        self.assertLess(radius[1],Q(13761253,10**6))
        for phases in ((Q(0),Q(0),Q(0)),MOUNTS,(Q(-2,9),Q(3,7),Q(-9,7))):
            vect=[((1-p*p)/(1+p*p),2*p/(1+p*p)) for p in phases]
            cosines=[Jet(CTX.interval(vect[i][0]*vect[j][0]+vect[i][1]*vect[j][1]))
                     for i,j in combinations(range(3),2)]
            candidate=gram_radius2(cosines).v
            xy,_=trace([(CTX.interval(c),CTX.interval(s)) for c,s in vect],(0,1,2))
            ref=xy[0]*xy[0]+xy[1]*xy[1]
            self.assertLessEqual(max(candidate.lower,ref.lower),min(candidate.upper,ref.upper))

    def test_central_cover_and_complete_apertures(self):
        self.assertGreater(triple_section()["radius"],Q(1,2))
        d=fixed_first_disk()
        self.assertGreater(d["det_abs_lower"],8)
        self.assertLess(d["first"],Q(591,1000))
        self.assertLess(d["second"],Q(1774,1000))
        K,face=global_forward()
        self.assertLess(K,Q(2071,100))
        self.assertLess(face,Q(128,100))

    def test_far_field_derivative_estimate(self):
        r=ring_certificate(Q(1,5),Q(6,5),192)
        self.assertLess(r["inner"],Q(154,100))
        self.assertLess(r["first"],Q(668,1000))
        self.assertLess(r["second"],Q(52,100))


if __name__=="__main__":
    unittest.main()
