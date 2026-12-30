"""Independent ray parity, derivative sanity checks and full-domain witness replay."""
from fractions import Fraction as Q
import unittest

from optical_tracking import (B,CLEAR,CTX,DISTANCE,GAP,INDEX,Jet,MOUNTS,ONE,SLOPE,ZERO,
                              control_angle,pair_annular_section,pair_cover,rotate,trace,triple_section)
from timed_trace import trace_rays


def fixed_phase_output(u,v):
    return trace([rotate(MOUNTS[0],0,0),rotate(MOUNTS[1],u,0),rotate(MOUNTS[2],v,0)],
                 (0,1,2))[0]


class CoupledTracking(unittest.TestCase):
    def test_physical_forward_parity(self):
        chart=dict(bx=Q(0),by=Q(0),tx=Q(0),ty=Q(0),d=Q(DISTANCE),g=Q(GAP))
        for i,p in enumerate(MOUNTS,1):
            chart.update({f"r{i}":SLOPE,f"n{i}":INDEX,f"p{i}":p,f"v{i}":Q(0)})
        for active in ((0,1,2),(1,2),(0,2),(0,1)):
            for i in range(3):
                chart[f"r{i+1}"] = SLOPE if i in active else Q(0)
            poses = [rotate(p,0,0) for p in MOUNTS]
            result,_ = trace(poses,active)
            inherited,_ = trace_rays((Q(0),),chart,160)
            for x,y in zip(result,inherited[0]):
                self.assertLessEqual(max(x.lower,y.lower),min(x.upper,y.upper))

    def test_optical_derivatives_sanity(self):
        u,v = Q(1,10),Q(-1,12)
        poses=[(Jet(ONE),Jet(ZERO)),control_angle(MOUNTS[1],u,0,0),control_angle(MOUNTS[2],v,0,1)]
        ans,_=trace(poses,(0,1,2))
        h=Q(1,10**5)
        center = fixed_phase_output(u,v)
        for axis,(a,b) in enumerate(((h,0),(0,h))):
            plus,minus=fixed_phase_output(u+a,v+b),fixed_phase_output(u-a,v-b)
            for j,z in enumerate(ans):
                one=(plus[j].midpoint-minus[j].midpoint)/(2*h)
                two=(plus[j].midpoint+minus[j].midpoint-2*center[j].midpoint)/h**2
                self.assertLess(abs(z.d[axis].midpoint-one),Q(1,10**8))
                self.assertLess(abs(z.h[2*axis].midpoint-two),Q(1,10**8))
        pp,mm,pm,mp=(fixed_phase_output(u+a*h,v+b*h) for a,b in ((1,1),(-1,-1),(1,-1),(-1,1)))
        for i,z in enumerate(ans):
            mixed=(pp[i].midpoint+mm[i].midpoint-pm[i].midpoint-mp[i].midpoint)/(4*h*h)
            self.assertLess(abs(z.h[1].midpoint-mixed),Q(1,10**8))

    def test_pair_all_phases_and_placements(self):
        covers=pair_cover()
        for c in covers.values():
            self.assertGreater(c["projection"],Q(24,100))
            self.assertLess(c["face2"],CLEAR**2)
        for key in ((0,1),(1,2)):
            self.assertLess(covers[key]["opposite"],Q(36,100))
            self.assertGreater(covers[key]["aligned"],Q(1,2))
        self.assertLess(covers[1,2]["lipschitz"],10)
        self.assertLess(pair_annular_section(),28)

    def test_triple_section_everywhere(self):
        record=triple_section()
        self.assertGreater(record["radius"],Q(1,2))
        self.assertLess(record["first"],Q(2,5))
        self.assertLess(record["first"]+record["second"],1)
        self.assertLess(record["face2"],CLEAR**2)


if __name__=="__main__":
    unittest.main()
