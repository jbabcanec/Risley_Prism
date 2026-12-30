"""Regular implicit geometry over arbitrary rational clocks, with standalone controller replay."""

from copy import deepcopy
from fractions import Fraction as Q
from unittest.mock import patch

import implicit_geometry as implicit
import stock


def check():
    # Sensor centers are exact decimal data. Feasibility is independently
    # guaranteed over this rectangle by monotonic variation of d in [50,200]
    # on a fixed meridional ray. Discovery below receives only stock optics.
    chart = stock.bounds.stock_domain((1,2)).chart_at()
    opts = {k:chart[k] for k in implicit.geo.OPTICS}
    eps = Q(1,100)
    for x,y in ((Q(5),Q(1,4)), (Q(8),Q(3,10)), (Q(15),Q(1,2))):
        times = [Q(0),Q(0)]
        pairs = [(x-eps,y-eps),(x+eps,y+eps)]
        result = implicit.try_implicit(times,pairs,eps,"pair",opts)
        assert stock.verify(times,pairs,eps,"pair",result)
        # Timing and equality targets are part of the stand-alone controller.
        # No supplied source chart or separate workpiece is needed to evaluate it.
        material = implicit.materialize(result,130)
        assert all(hi-lo <= Q(1,2**130) for lo,hi in material.values())
        assert material["by"][0] <= y <= material["by"][1]
    # Noncoplanar rays, nontrivial glass, and both orientations. Two rational
    # clocks provide four independent screen pins. Rounding the centers changes
    # the scanner, so simply returning the generating geometry cannot certify it.
    chart = stock.bounds.stock_domain((1,3),signs=(1,-1)).chart_at()
    chart.update(v1=Q(1,128),v3=Q(-1,160),p1=Q(5,8),p3=Q(-7,8),
                 tx=Q(1,70),ty=Q(-1,80),bx=Q(1,3),by=Q(-2,7),d=Q(100),g=Q(8))
    schedule = [Q(-7,13),Q(11,17),Q(5,9)]
    hits = stock.timed_trace.trace_rays(schedule,chart,128)[0]
    data = [tuple(Q(round(v.midpoint*10**8),10**8) for v in hit) for hit in hits]
    times = [schedule[0]]*2+[schedule[1]]*2+[schedule[2]]
    opts = {k:chart[k] for k in implicit.geo.OPTICS}
    for rank in range(1,5):
        pairs = []
        for i,row in enumerate(data[:2]):
            delta = [eps if 2*i+j < rank else 0 for j in (0,1)]
            pairs.extend(tuple(v+sign*d for v,d in zip(row,delta)) for sign in (-1,1))
        pairs.append(data[2])
        with patch.object(implicit.geo,"_exact_orient",side_effect=AssertionError("unneeded exact clock root")):
            result = implicit.try_implicit(times,pairs,eps,"pair",opts)
            assert result and len(result["chart_exact"]["solved_geometry"]) == rank
            # Verifying an implicit scanner never calls a feasibility solver.
            with patch.object(implicit.geo,"_linear_geometry",side_effect=AssertionError("replay ran a solver")):
                assert stock.verify(times,pairs,eps,"pair",result)
                ranges = implicit.materialize(result,142)
                assert len(ranges) == 4
                rounded = opts | {k:(lo+hi)/2 for k,(lo,hi) in ranges.items()}
                independent_hits = stock.timed_trace.trace_rays(schedule,rounded,224)[0]
                for h in range(rank):
                    i,j = divmod(h,2)
                    physical = independent_hits[i][j]
                    assert max(abs(physical.lower-data[i][j]),abs(physical.upper-data[i][j])) < Q(1,2**125)
        for field in ("screen_equalities","solved_geometry","free_geometry","optics"):
            bad = deepcopy(result)
            bad["chart_exact"][field] = {}
            if field == "free_geometry" and rank == 4:
                bad["chart_exact"][field] = {"d":"50"}
            assert not stock.verify(times,pairs,eps,"pair",bad)
        changed = pairs[:-1]+[(pairs[-1][0]+1,pairs[-1][1])]
        assert not stock.verify(times,changed,eps,"pair",result)
    # Empty intersections and out-of-range optical or geometric settings
    # provide no implicit witness.
    assert implicit.try_implicit([0,0],[(8,0),(8,1)],eps,"pair",opts) is None
    assert implicit.try_implicit(times,pairs,eps,"pair",opts | {"r1":Q(1)}) is None
    assert implicit.try_implicit([0,0],[(10**6-eps,0),(10**6+eps,0)],eps,"pair",opts) is None
    print("Regular ranks 1 through 4, native hardware, aperture and screen replay, "
          "standalone controller evaluation, and tamper controls passed.")


if __name__ == "__main__":
    check()
