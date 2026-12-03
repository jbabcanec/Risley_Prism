"""Independent entry-point, optical-clock and branch-and-bound controls for the stock search."""

from fractions import Fraction as Q
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import obstruction
import stock
import stock_search as search


def _positive_cosine(turns):
    reduced = turns % 1
    return reduced < Q(1,4) or reduced > Q(3,4)


def clock_controls():
    # For the extremal motors these turns are exact fractions. Check every
    # candidate mth root on the unit circle, including the negative end and
    # the stalled rotor. The periodic comparison uses only rational arithmetic.
    for profile, (_, cap) in stock.PROFILES.items():
        for m in range(2,69):
            for step in (-cap/20, Q(0), cap/20):
                keep = [k for k in range(m)
                        if all(_positive_cosine(2**j*(k+step)/m) for j in range(m.bit_length()))]
                assert keep == [0]
        for m in (2,3,15,16,37):
            t = Q(-1,20*m)
            g = stock.stock_graph([t,t,0], [(0,0)]*3, Q(1), profile)
            assert g.denominator == 20*m and g.outputs[0] == g.outputs[1] != g.outputs[2]
            for j in (1,2,3):
                tags = [label for label in g.labels if label.startswith(f"s{j}_principal_")]
                assert len(tags) == m.bit_length()
            assert sum(label.endswith("_aperture") for label in g.labels) == 12
            assert max(sum(degree for _,degree in monomial)
                       for _,p in g.atoms for monomial in p) == 4


def finite_cover_controls():
    times, eps, margin = [Q(-1,7), Q(0), Q(2,13)], Q(1,100), Q(1,200)
    total = {}
    for profile, expected_signed_placements in (("pair",12),("triple",8)):
        target = [(4,0)]*len(times)
        answer, count = search.cover_search(times, target, eps, profile, margin, max_nodes=1)
        assert count == 1 and stock.verify(times, target, eps, profile, answer)
        # Large screen observations exclude every geometry at each root even
        # after allowance for all optical representatives in its subtree.
        far = [(10**8,0)]*len(times)
        answer, count = search.cover_search(times, far, eps, profile, margin)
        assert answer is None and count == expected_signed_placements
        assert search.cover_search(times,target,eps,profile,margin,max_nodes=0) == (None,0)
        total[profile] = count
    # Exercise the promised leaf oracle itself beyond the precision of its
    # initial interval arithmetic. It must terminate on infeasible fibers too.
    tiny = Q(1,2**110)
    fixed = search.bounds.stock_domain((1,2)).chart_at()
    tight = [(8,Q(3,10))]*len(times)
    chart = search.margin_geometry(times,tight,tiny,fixed,tiny/2,Q(1,10))
    assert stock.stock_result(times,tight,tiny,chart,"pair",bits=256,exact_contact=False)
    assert search.margin_geometry(times,far,tiny,fixed,tiny/2,Q(1,10)) is None
    return total


def _run_checked(command):
    ran = subprocess.run(command,capture_output=True,text=True,timeout=30)
    if ran.returncode != 0:
        raise AssertionError((ran.returncode, ran.stderr[-1000:], ran.stdout[-1000:]))
    return json.loads(ran.stdout)


def original_cli_control():
    times, pairs, eps, native, _ = obstruction.family(contact=True, center=Q(3,10))
    with TemporaryDirectory() as d:
        tmp = Path(d)
        work, lens, receipt = (tmp/p for p in ("record.json","chart.json","receipt.json"))
        work.write_text(json.dumps({"timestamps":list(map(str,times)),
                                    "observations":[list(map(str,x)) for x in pairs],
                                    "epsilon":str(eps)}),encoding="utf-8")
        lens.write_text(json.dumps({k:str(v) for k,v in native.items()}),encoding="utf-8")
        arg = [sys.executable,"-S","-B",str(stock.public.HERE/"decide_workpiece.py"),str(work)]
        result = _run_checked([*arg,"--check",str(lens),"--output",str(receipt)])
        assert result["certificate"]["kind"] == "mixed_timed_chart_v1"
        assert _run_checked([*arg,"--verify",str(receipt)]) == {"verified":True,"status":"YES"}


def blind_boundary_control():
    # A rational input specified directly, without generating a scanner or
    # passing hidden optics to discovery. The paired y readings impose an
    # exact, ordinarily rounded 0.300 mm hit at a positive measurement tolerance.
    t, p, eps = [Q(0),Q(0)], [(Q(8),Q(29,100)),(Q(8),Q(31,100))], Q(1,100)
    answer = search.fast_yes(t,p,eps,"pair")
    assert stock.verify(t,p,eps,"pair",answer)
    conflict = [p[0], (p[1][0],p[1][1]+Q(1,2**128))]
    no = stock.complete_decision(t,conflict,eps,"pair")
    assert no["status"] == "NO" and stock.verify(t,conflict,eps,"pair",no)
    assert not stock.verify(t,p,eps,"pair",no)
    times, pairs, eps, _, _ = obstruction.family(contact=True, center=Q(3,10))
    assert abs(pairs[0][0]-pairs[-1][0]) > 2*eps
    epoch = Q(10**440)
    absolute = [epoch+t for t in times]
    answer = search.fast_yes(absolute,pairs,eps,"pair")
    assert answer["phase_origin_s"] == str(epoch)
    assert stock.verify(absolute,pairs,eps,"pair",answer)
    wrong_epoch = answer | {"phase_origin_s":str(epoch+Q(1,2))}
    assert not stock.verify(absolute,pairs,eps,"pair",wrong_epoch)
    # With the generating chart omitted, the nearly opposite y bands can
    # still be anchored across a positive lapse smaller than 2^-256 s.
    times, pairs, eps, _, slack = obstruction.family(256,distinct=True)
    assert slack > 0 and len(set(times)) == len(times) and 0 < times[1] < Q(1,2**256)
    answer = search.fast_yes(times,pairs,eps,"pair")
    assert stock.verify(times,pairs,eps,"pair",answer)
    # The all-phase face majorant increases monotonically with |b_y| for
    # this axial-launch stack. This endpoint controls any center used by
    # the obstruction family, including every intermediate rational center.
    radii = obstruction.centerline_bound(obstruction.scanner(Q(1,2)))
    assert max(max(stage) for stage in radii) < Q(1558,1000) < stock.RADIUS
    return len(times)


if __name__ == "__main__":
    start = perf_counter()
    clock_controls()
    excluded_roots = finite_cover_controls()
    original_cli_control()
    count = blind_boundary_control()
    print(json.dumps({"stock_clock_and_full_turn_graph":"passed",
                      "first_adaptive_node":"YES in pair and triple",
                      "far_target_roots_pruned":excluded_roots,
                      "original_cli_supplied_mixed_chart":"verified",
                      "blind_exact_contacts":"two-reading static and moving",
                      "blind_subgrid_distinct_times":"verified",
                      "blind_moving_rows":count,
                      "elapsed_s":round(perf_counter()-start,3)},indent=2))
