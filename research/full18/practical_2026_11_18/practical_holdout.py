"""Frozen six-workpiece challenge of the combined practical decision stages."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from boundary_fit_battery import fixture
from timed_trace import HERE
from decide_workpiece import CLOCK20, practical_result, verify_result

# Chosen before testing the follow-up slow-motion algorithm. The last three
# deliberately stress the regime that defeated the original frozen fitter.
CASES = (8,9,10,11,15,19)
BUDGET = 45


def code_hash():
    implementation = ("geometry_fiber.py","boundary_fit.py","geometry_fiber_slow.py","boundary_fit_slow.py",
                      "boundary_fit_battery.py","timed_trace.py","time_groups.py","oscillation.py","spectral_support.py")
    files = [*(HERE/k for k in implementation), HERE.parent/"feasibility_2026_11_18"/"blind_fit.py",
             HERE.parent/"total_decision_2026_11_18"/"decide_workpiece.py"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run(cases=CASES, budget=BUDGET):
    results = []
    frozen = code_hash()
    for case in cases:
        pairs,eps = fixture(case)
        start = perf_counter()
        proof = practical_result(CLOCK20,pairs,eps,budget,phase3=False)
        elapsed = perf_counter()-start
        if proof:
            if proof["status"]!="YES" or not verify_result(CLOCK20,pairs,eps,proof):
                raise AssertionError("incorrect verdict on a certified feasible input")
        results.append({"case":case,"seconds":round(elapsed,4),"result":proof})
        print(case,"YES" if proof else "no practical certificate",round(elapsed,3),flush=True)
    if frozen != code_hash():
        raise RuntimeError("Solver changed during the frozen evaluation")
    return {"cases":list(cases),"proposal_budget_per_case_seconds":budget,
            "source_sha256":frozen,"results":results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--budget-followup",action="store_true",
                        help="repeat the two original misses with the standard 90-second proposal budget")
    args = parser.parse_args()
    if args.replay:
        saved = json.loads(args.replay.read_text(encoding="utf8"))
        assert list((11,15) if args.budget_followup else CASES)==[r["case"] for r in saved["results"]]
        for r in saved["results"]:
            if r["result"]:
                pairs,eps = fixture(r["case"])
                assert verify_result(CLOCK20,pairs,eps,r["result"])
        print("Replayed every returned scanner on its original 400 coordinate bands.")
    else:
        result = run((11,15),90) if args.budget_followup else run()
        if args.output:
            args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
