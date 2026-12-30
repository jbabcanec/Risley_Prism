"""Single-coordinate perturbation controls and exact replay for the two-ray bound."""

from fractions import Fraction as Q
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import argparse
import json
import sys
from random import Random

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"practical_2026_11_18"))
from timed_trace import trace, timed_result
from decide_workpiece import CLOCK20, header, practical_result, verify_result
from endpoint_motion import checked, find, displacement, sqrt_up
from observable_guards import cover


def make(duration):
    chart = dict(v1="1/7",v2="-1/9",v3="1/18",r1="1/23",r2="-1/48",r3="1/39",
                 p1="1/13",p2="-1/17",p3="1/33",n1="1.55",n2="1.62",n3="1.43",
                 g="8",d="115",tx="0.115",ty="-0.007",bx="1",by="0.25")
    times = list(CLOCK20)
    base = trace(times,chart,128)[0]
    shifted = trace(times,dict(chart,bx="2"),128)[0]
    # Put the extra exposure next to the row with the largest response to
    # source translation. This makes the constructed upper bound especially sharp.
    gains = [b[0].midpoint-a[0].midpoint for a,b in zip(base,shifted)]
    anchor = max(range(len(times)),key=gains.__getitem__)
    edited = anchor+1 if anchor+1<len(times) else anchor-1
    times[edited] = times[anchor]+duration
    hits = trace(times,chart,128)[0]
    pairs = [tuple(Q(round(c.midpoint*10**14),10**14) for c in hit) for hit in hits]
    change = Q(3,100000)
    pairs[edited] = (pairs[edited][0]+change,pairs[edited][1])
    midway = dict(chart,bx=str(1+Q(round(change/(2*gains[anchor])*10**16),10**16)))
    return tuple(times),tuple(pairs),midway,tuple(sorted((anchor,edited)))


def replay():
    print("Screen-conditioned angular covers:",cover(1),cover(2))
    for name in ("pulse_ps","pulse_fs"):
        work = json.loads((HERE/(name+".json")).read_text())
        times = tuple(map(Q,work["timestamps"]))
        pairs = tuple(tuple(map(Q,p)) for p in work["observations"])
        proof = json.loads((HERE/(name+"_results.json")).read_text())
        for key in ("below","above"):
            d = proof[key]
            assert verify_result(times,pairs,Q(d["epsilon"]),d)
        corrupt = deepcopy(proof["below"])
        corrupt["certificate"]["permitted_displacement_upper"] = "0"
        assert not verify_result(times,pairs,Q(corrupt["epsilon"]),corrupt)
        p = proof["below"]["certificate"]
        i,j = p["rows"]
        eta = Q(proof["above"]["max_component_error_upper"])
        # The candidate provides the radius budget for every better fit.
        radius = sqrt_up(max(sum((abs(x)+eta)**2 for x in pairs[k]) for k in (i,j)))
        bound = displacement(radius,abs(times[i]-times[j]))
        lower = (max(abs(a-b) for a,b in zip(pairs[i],pairs[j]))-bound)/2
        assert str(lower) == proof["optimum_lower"] and eta >= lower
        if "blind" in proof:
            assert verify_result(times,pairs,Q(proof["blind"]["epsilon"]),proof["blind"])
        print(name, float(lower),float(eta), "all certificates replayed")
    physical_controls()


def physical_controls():
    rng = Random(701654)
    count = 0
    radii = set()
    for trial in range(30):
        chart = dict(tx=Q(rng.randrange(-34,35),100),ty=Q(rng.randrange(-31,32),100),
                     bx=rng.randint(-4,4),by=rng.randint(-4,4),
                     g=rng.randint(2,15),d=rng.randint(51,199))
        for j in (1,2,3):
            for key,lo,hi,den in (("v",-56,56,100),("p",-14,14,100),
                                  ("r",-28,28,100),("n",130,180,100)):
                chart[key+str(j)] = Q(rng.randint(lo,hi),den)
        t = Q(rng.randint(-130,130),20)
        dt = Q(1,10**(8+trial%17))
        outcomes = trace((t,t+dt),chart,192)
        if outcomes is None:
            continue
        hits,_ = outcomes
        radius = sqrt_up(max(sum(max(abs(x.lower),abs(x.upper))**2 for x in p) for p in hits))
        real_upper = sqrt_up(sum(max(abs(a.upper-b.lower),abs(b.upper-a.lower))**2
                                 for a,b in zip(*hits)))
        assert real_upper <= displacement(radius,dt)
        radii.add(0 if radius<=24 else 1 if radius<=34 else 2)
        count += 1
    assert count>=20 and len(radii)==3
    print(count,"independent full-ray controls passed across the three radius regimes.")


def generate(blind=False):
    for name,dt in (("pulse_ps",Q(1,10**12)),("pulse_fs",Q(1,10**14))):
        times,pairs,midway,rows = make(dt)
        eps = Q(5,10**7)
        start = perf_counter()
        p = find(times,pairs,eps)
        seconds = perf_counter()-start
        assert p and p["rows"] == list(rows)
        no = header(times,pairs,eps) | {"status":"NO","certificate":p}
        high = Q(150001,10**10)
        point = timed_result(times,pairs,high,midway)
        assert point
        yes = header(times,pairs,high) | point
        eta = Q(yes["max_component_error_upper"])
        i,j = rows
        radius = sqrt_up(max(sum((abs(x)+eta)**2 for x in pairs[k]) for k in rows))
        bound = displacement(radius,dt)
        lower = (max(abs(a-b) for a,b in zip(pairs[i],pairs[j]))-bound)/2
        assert Q(0)<lower<=eta and checked(times,pairs,lower-Q(1,10**13),i,j)
        body = {"timestamps":list(map(str,times)),"observations":[list(map(str,p)) for p in pairs],
                "epsilon":str(eps)}
        evidence = {"below":no,"above":yes,"optimum_lower":str(lower),"no_seconds":seconds,
                    "upper_source":"constructed source translation independently retraced on all rows"}
        if blind:
            start = perf_counter()
            found = practical_result(times,pairs,high,60)
            evidence["blind_seconds"] = perf_counter()-start
            if found:
                assert found["status"]=="YES" and verify_result(times,pairs,high,found)
                evidence["blind"] = found
        for suffix,obj in (("",body),("_results",evidence)):
            (HERE/(name+suffix+".json")).write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
        print(name,"global interval",float(lower),float(eta),"seconds",seconds,"blind","blind" in evidence,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("--blind",action="store_true")
    args=parser.parse_args()
    if args.generate:
        generate(args.blind)
    else:
        replay()
