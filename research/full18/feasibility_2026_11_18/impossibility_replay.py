"""Replay analytic constants, endpoint fits and full-prior rejection controls."""

import sys
from fractions import Fraction as Q
from pathlib import Path

from impossibility_checks import circle_error_if_within, fast_checks, first_spot_bound, flat_prediction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "certificate_engine"))
from interval import tan_pi_fraction


def controls():
    beam = tan_pi_fraction(5, 36, bits=100)
    wedge = tan_pi_fraction(1, 10, bits=100)
    assert Q(23,50) < beam.lo <= beam.hi < Q(47,100)
    assert Q(31,100) < wedge.lo <= wedge.hi < Q(13,40)
    assert Q(3,20) < tan_pi_fraction(1,20,bits=100).lo
    assert Q(3,5) < tan_pi_fraction(7,40,bits=100).lo
    sin2 = wedge.hi**2/(1+wedge.hi**2)
    kick = Q(93,200)
    assert (Q(9,5)**2-1)*sin2 < kick**2
    assert kick**2*sin2 < Q(29,200)**2
    assert beam.hi**2/(1+beam.hi**2) < Q(43,100)**2
    assert 1/(1+2*beam.hi**2) > Q(4,5)**2
    assert Q(83,100)**2 < Q(13,10)**2-1
    for zprev,z in zip([Q(4,5),Q(1,5),Q(1,76)], [Q(1,5),Q(1,76),Q(1,17500)]):
        assert z*z+3*z <= zprev*zprev
    assert Q(18,25)**2 + kick**2 < 1-Q(1,2)**2
    assert Q(173,200)**2 < Q(7,4)**2/(1+Q(7,4)**2)
    assert first_spot_bound() == Q(1348889,2075)
    assert fast_checks([(0,700)]*200,1)["status"] == "NO"
    assert fast_checks([(0,700)]*200,21) is None
    far = [(0,0)]*199 + [(5_000_000,0)]
    assert fast_checks(far,1)["method"] == "screen_radius_support"
    for p in [(116,-116),(Q(1,3),Q(-5,7)),(0,0)]:
        found = fast_checks([p]*200,0)
        assert flat_prediction(found["chart"]) == p
    # An exact nonconstant circle, constructed from rational coordinate
    # recurrences without using any trial hardware or fitter in the module.
    x,y = Q(-49)*Q(99,101), Q(-49)*Q(20,101)
    rec = []
    for j in range(200):
        rec.append((x,y))
        x,y = (63*x+16*y)/65, (-16*x+63*y)/65
    result = fast_checks(rec,0)
    assert result["method"] == "single_prism_circle"
    assert circle_error_if_within(result["chart"],rec,0) == 0
    rec[-1] = rec[-1][0]+Q(1,1000), rec[-1][1]
    assert fast_checks(rec,0) is None
    assert fast_checks(rec,Q(1,1000))["status"] == "YES"


if __name__ == "__main__":
    controls()
    print("Verified prior inequalities, two global exclusions, flat exact fits and the spinning-circle boundary.")
