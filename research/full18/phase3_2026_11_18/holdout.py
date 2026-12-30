"""Freeze the blind 200-spot short-arc evaluation outside the development records."""

import argparse
import hashlib
import json
import os
import subprocess
from fractions import Fraction as Q
from pathlib import Path
from random import Random
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"practical_2026_11_18"
sys.path.insert(0,str(PREVIOUS))
from boundary_fit_battery import fixture
from timed_trace import trace, timed_result
from decide_workpiece import CLOCK20, header, verify_result, practical_result

CASES = (23,27,31,35,"mixed")
NOISE_CASES = ("mixed","interior","correlated")
BUDGET = 60


def workpiece(case):
    if isinstance(case,int):
        return fixture(case)
    seeds = {"mixed":274364,"interior":380472,"correlated":380473}
    rng = Random(seeds[case])
    chart = dict(tx="0.07",ty="-0.09",bx="-2.5",by="3.1",g="9",d="115")
    if case != "mixed":
        chart = dict(tx=Q(rng.randint(-15,15),100),ty=Q(rng.randint(-15,15),100),
                     bx=Q(rng.randint(-40,40),10),by=Q(rng.randint(-40,40),10),
                     g=rng.randint(3,14),d=rng.randint(60,185))
    for j in (1,2,3):
        for key,lo,hi,den in (("v",-43,43,10000),("r",-18,18,100),
                               ("p",-12,12,100),("n",135,175,100)):
            chart[key+str(j)] = str(Q(rng.randint(lo,hi),den))
    hits,guards = trace(CLOCK20,chart,128)
    assert all(Q(v)>0 for v in guards.values())
    eps = Q(1,100000)
    pairs = []
    previous = [Q(0),Q(0)]
    for i,hit in enumerate(hits):
        row = []
        for j,interval in enumerate(hit):
            if case == "mixed" and (2*i+j)%11==0:
                noise = Q(rng.choice((-1,1)))*(eps-Q(1,10**10))
            else:
                noise = eps*Q(rng.randint(-99999,99999),100000)
                if case == "correlated":
                    noise = Q(round((3*previous[j]+noise)/4*10**14),10**14)
            previous[j] = noise
            y = Q(round(interval.midpoint*10**14),10**14) + noise
            assert max(abs(y-interval.upper),abs(y-interval.lower)) <= eps
            row.append(y)
        pairs.append(tuple(row))
    return tuple(pairs),eps


def sources():
    sources = [HERE/name for name in ("slow_arc.py","slow_modes.py","slow_walls.py","slow_fiber.py")]
    sources.extend((PREVIOUS/"timed_trace.py",PREVIOUS/"boundary_fit_battery.py",
                    PREVIOUS/"boundary_fit_slow.py",PREVIOUS/"geometry_fiber_slow.py",
                    HERE.parent/"feasibility_2026_11_18/blind_fit.py"))
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def run(path):
    rows = []
    frozen = sources()
    for case in CASES:
        pairs,eps = workpiece(case)
        start = perf_counter()
        payload = json.dumps([[[str(x),str(y)] for x,y in pairs],str(eps)])
        env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        proof = None
        try:
            worker = subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--worker"],
                                    input=payload,text=True,capture_output=True,timeout=BUDGET,
                                    check=True,env=env)
            chart = json.loads(worker.stdout)
            if chart:
                checked = timed_result(CLOCK20,pairs,eps,chart)
                if checked:
                    proof = header(CLOCK20,pairs,eps) | checked
        except subprocess.TimeoutExpired:
            pass
        elapsed = perf_counter()-start
        if proof:
            assert proof["status"]=="YES" and verify_result(CLOCK20,pairs,eps,proof)
        rows.append({"case":case,"seconds":round(elapsed,4),
                     "input_sha256":header(CLOCK20,pairs,eps)["timed_workpiece_sha256"],"decision":proof})
        print(case, "YES" if proof else "no fast certificate",round(elapsed,3),flush=True)
    assert frozen == sources(), "implementation changed during evaluation"
    path.write_text(json.dumps({"proposal_budget_seconds":BUDGET,"files":frozen,"results":rows},
                               indent=2)+"\n",encoding="utf8")


def noise_run(path):
    # Qualify the independent strip solver on the original mixed holdout and
    # two unseen noise forms. Also time the integrated 200-spot command stages.
    from mixed_band import propose
    frozen = hashlib.sha256((HERE/"mixed_band.py").read_bytes()).hexdigest()
    rows = []
    for case in NOISE_CASES:
        pairs,eps = workpiece(case)
        start = perf_counter()
        chart = propose(pairs,eps,times=CLOCK20)
        elapsed = perf_counter()-start
        standalone = timed_result(CLOCK20,pairs,eps,chart) if chart else None
        start = perf_counter()
        proof = practical_result(CLOCK20,pairs,eps,BUDGET)
        total = perf_counter()-start
        if proof:
            assert proof["status"]=="YES" and verify_result(CLOCK20,pairs,eps,proof)
        rows.append({"case":case,"input_sha256":header(CLOCK20,pairs,eps)["timed_workpiece_sha256"],
                     "standalone_seconds":elapsed,"standalone":header(CLOCK20,pairs,eps)|standalone if standalone else None,
                     "seconds":total,"decision":proof})
        print(case,"two searches:",bool(standalone),bool(proof),round(total,3),flush=True)
    assert hashlib.sha256((HERE/"mixed_band.py").read_bytes()).hexdigest()==frozen
    path.write_text(json.dumps({"proposal_budget_seconds":BUDGET,"mixed_band_sha256":frozen,
                               "results":rows},indent=2)+"\n",encoding="utf8")


def replay(path,noise=False):
    saved = json.loads(path.read_text(encoding="utf8"))
    assert list(NOISE_CASES if noise else CASES) == [r["case"] for r in saved["results"]]
    for row in saved["results"]:
        pairs,eps = workpiece(row["case"])
        assert row["input_sha256"] == header(CLOCK20,pairs,eps)["timed_workpiece_sha256"]
        if row["decision"]:
            assert row["decision"]["status"] == "YES" and verify_result(CLOCK20,pairs,eps,row["decision"])
        if row.get("standalone"):
            assert verify_result(CLOCK20,pairs,eps,row["standalone"])
    print("Rebuilt all feasible workpieces and replayed every returned scanner.")


if __name__ == "__main__":
    if sys.argv[1:]==["--worker"]:
        from slow_arc import propose
        data,eps=json.load(sys.stdin)
        print(json.dumps(propose([tuple(map(Q,p)) for p in data],Q(eps),times=CLOCK20)))
        raise SystemExit
    ap = argparse.ArgumentParser(description=__doc__)
    arg = ap.add_mutually_exclusive_group(required=True)
    arg.add_argument("--output",type=Path)
    arg.add_argument("--replay",type=Path)
    ap.add_argument("--noise",action="store_true",help="run the three different bounded-noise controls")
    args = ap.parse_args()
    if args.replay:
        replay(args.replay,args.noise)
    elif args.noise:
        noise_run(args.output)
    else:
        run(args.output)
