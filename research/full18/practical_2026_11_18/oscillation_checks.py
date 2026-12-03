"""Reproduce the 200-row full-prior NO and boundary controls."""

from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter
import sys

from oscillation import directions, oscillation_no, verify_oscillation

FULL18 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FULL18/"feasibility_2026_11_18"))
from impossibility_checks import flat_prediction, flat_witness


def rotating_scan(radius, step):
    """Independent exact moving three-wedge trace for a legal speed step.

    All prisms co-rotate, the beam is axial and the source centered. Choose
    rational Snell momenta in the meridional plane, then rotate the trace.
    """
    location = momentum = Q(0)
    for stage,t in enumerate((Q(1,10), Q(2,9), Q(2,5))):
        outgoing, z = 2*t/(1+t*t), (1-t*t)/(1+t*t)
        a = Q(17,5)
        index = (a*a+momentum**2)/(2*a)
        H = a-index
        slope = (outgoing-momentum)/(H-z)
        assert H**2+momentum**2 == index**2 and outgoing**2+z**2 == 1
        assert Q(13,10) <= index <= Q(9,5) and 0 < slope < Q(32,100)
        assert H-slope*momentum > 0 and z-slope*outgoing > 0
        h = (3+slope*location)/(1-slope*momentum/H)
        exit_spot = location+h*momentum/H
        target = Q(12) if stage < 2 else (radius-exit_spot)*z/outgoing+slope*exit_spot
        air = target-slope*exit_spot
        assert h > 0 and air > 0
        if stage == 2:
            assert 50 <= target <= 200
        location = exit_spot+air*outgoing/z
        momentum = outgoing
    assert location == radius and 0 < step < Q(3,5)
    c,s = (1-step*step)/(1+step*step), 2*step/(1+step*step)
    x,y = Q(radius), Q(0)
    out = []
    for _ in range(200):
        out.append((x,y))
        x,y = c*x-s*y, s*x+c*y
    return out


def check():
    t = Q(11,10)  # 7*pi/20 < 11/10
    assert t-t**3/6+t**5/120 < Q(73,81)
    assert 1-t*t/2+t**4/24-t**6/720 > Q(4,9)
    assert Q(263,250)**2 > 1+Q(13,40)**2 and Q(93,10)**2 > 86
    assert Q(8,15)**2 < Q(2,7)
    times = tuple(Q(i,20) for i in range(200))
    dirs = directions((Q(1),Q(0)),1)
    pairs = [tuple(100*v for v in dirs[k%4]) for k in range(200)]
    lower = Q("0.343003963220323")
    upper = Q("0.343003963220325")
    start = perf_counter()
    proof = oscillation_no(times,pairs,lower)
    end = perf_counter()
    assert proof and len(proof["rows"]) == 200 and verify_oscillation(times,pairs,lower,proof)
    replay = perf_counter()
    assert not verify_oscillation(times,pairs,upper,proof)
    assert oscillation_no(times,pairs,upper) is None
    for p in set(pairs):
        candidate = flat_witness([p],0)
        assert candidate and flat_prediction(candidate["chart"]) == p
    assert flat_prediction(flat_witness(pairs,100)["chart"]) == (0,0)
    assert not oscillation_no(times[:2],pairs[:2],lower)
    changed = deepcopy(proof)
    changed["first_direction"] = ["0","1"]
    assert not verify_oscillation(times,pairs,lower,changed)
    changed_times = list(times)
    changed_times[-1] += Q(1,10**12)
    assert not verify_oscillation(changed_times,pairs,lower,proof)
    assert oscillation_no(times,rotating_scan(100,Q(1,3)),0) is None
    print(f"200 distinct 20-Hz rows, full-prior NO at epsilon={float(lower):.15f}; "
          f"search {end-start:.3f} s, replay {replay-end:.3f} s")
    print(f"Receipt gap {float(Q(proof['minimum_proved_gap'])):.3g} in weakest d slab "
          f"{proof['weakest_screen_distance_interval']}.")
    print(f"Gate inconclusive at {float(upper):.15f}; four individual flat witnesses, "
          "allowed nonconstant radius-100 control and receipt mutation checks passed.")


if __name__ == "__main__":
    check()
