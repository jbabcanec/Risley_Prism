"""Independent checks of the field comparison, motor dynamics and planar lift."""
from fractions import Fraction as Q
from random import Random
import unittest

if __package__:
    from . import envelope as env
else:
    import envelope as env


class EnvelopeChecks(unittest.TestCase):
    def test_exact_motor_edge(self):
        self.assertEqual(env.motor_displacements(0,0,2,5,1),(-1,1))
        self.assertEqual(env.motor_displacements(0,0,4,1,1),(-3,3))
        self.assertEqual(env.motor_displacements(1,1,2,1,0),(2,2))
        self.assertIsNone(env.motor_displacements(1,-1,1,1,1))
        self.assertEqual(env.motor_displacements(1,1,0,1,2),(0,0))
        # Independent trapezoidal integration of all breakpoints of the
        # min/max of the three affine velocity ceilings.
        rng=Random(221120)
        for _ in range(160):
            h,g,w=[Q(rng.randrange(1,22),7) for _ in range(3)]
            u,v=[Q(rng.randrange(-8,9),8)*w for _ in range(2)]
            got=env.motor_displacements(u,v,h,w,g)
            if abs(u-v)>g*h:
                self.assertIsNone(got)
                continue
            def area(u,v):
                grid=sorted({s for s in (0,h,(v-u+g*h)/(2*g),(w-u)/g,h-(w-v)/g) if 0<=s<=h})
                def f(t):
                    return min(w,u+g*t,v+g*(h-t))
                return sum((b-a)*(f(a)+f(b))/2 for a,b in zip(grid,grid[1:]))
            self.assertEqual(got,(-area(-u,-v),area(u,v)))

    def test_planar_accelerated_disk(self):
        out=env.planar_accelerated(1,Q(1,2),1,Q(1,2),Q(1,2))
        self.assertEqual(out["error"],0)
        self.assertLess(out["speed"],Q(54,100))
        self.assertLess(out["accel"],Q(98,100))
        with self.assertRaises(ValueError):
            env.planar_accelerated(1,1,1,Q(1,2),Q(1,2))
        # -1 and the conjugate pair with real part 3/4 saturate the field
        # singular-value bound at radius 1/2.
        c=Q(3,4)
        s=2*c-1
        self.assertEqual(2*(1-c*c),(3-2*s-s*s)/2)

    def test_calibrated_pair_and_global_comparison(self):
        pair=env.tuned_pair.certify()
        self.assertGreater(env.tuned_pair.boresight(pair["slope_lo"]).lower,0)
        self.assertLess(env.tuned_pair.boresight(pair["slope_hi"]).upper,0)
        self.assertGreater(pair["radial_span_lower"],Q(1,2))
        self.assertLess(pair["face_radius_squared_upper"],env.optical_tracking.CLEAR**2)
        self.assertGreater(pair["uniform_speed_lower"],Q(56768,10**8))
        self.assertGreater(env.tuned_pair.certify(epsilon=Q(1,10**9))["speed_lower"],0)
        disk=env.matched_disk()
        self.assertGreater(Q(disk["best_design_gain_lower"]),195)
        self.assertLess(Q(disk["best_design_gain_upper"]),1762)
        self.assertEqual(Q(disk["euclidean_tolerance_gain_lower"]),250)

    def test_rim_obstruction_acquisition_and_motor_budget(self):
        from rim_upper import rim_obstruction
        eps,t=Q(1,100),Q(11,50)
        exact=rim_obstruction(eps,0,t,1,1)
        self.assertLess(exact["speed_upper"],Q(81885,10**6))
        self.assertGreater(exact["speed_upper"],Q(81884,10**6))
        self.assertIsNone(rim_obstruction(eps,eps,t,1,1))
        self.assertLess(rim_obstruction(eps/10,0,t,1,1)["speed_upper"],exact["speed_upper"])
        with self.assertRaises(ValueError):
            rim_obstruction(eps,2*eps,t,1,1)


if __name__=="__main__":
    unittest.main()
