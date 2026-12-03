"""Development controls for full-record assessment and precision refinement.

All three cases were selected because of known prior solver defects. They are
development controls, not held-out recovery-rate evidence. Truth is used only
to generate observations and score estimates, box membership and bound coverage.

From the repository root:
  python experiments/solver_finish_2026_11_01/recovery_checks.py --stage
  python experiments/solver_finish_2026_11_01/recovery_checks.py
  python experiments/solver_finish_2026_11_01/recovery_checks.py --certify
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "agent_completion"))
import numpy as np
import scipy
from polish_probe import ben
from risley_lattice.model import case_at, vec2pat
from risley_lattice.precision import polish_extended
from risley_lattice.recover import assess18

ETAS = (1e-8, 1e-7)
CONTROLS = ("g1_214731", "ben90", "false_accept371451")


def read_source(case, method):
    path = HERE / "agent_completion" / (case + ".jsonl")
    data = path.read_bytes()
    row = next(r for r in map(json.loads, data.decode().splitlines())
               if r["method"] == method)
    return np.array(row["x"]), dict(path=str(path.relative_to(ROOT)),
                                   sha256=hashlib.sha256(data).hexdigest(), method=method)


def target(case):
    if case == "g1_214731":
        truth, n, duration = case_at(214731), 1600, 80.
    elif case == "ben90":
        truth, n, duration = ben(90), 200, 10.
    elif case == "false_accept371451":
        truth, n, duration = case_at(371451), 200, 10.
    else:
        raise ValueError(case)
    return truth, vec2pat(truth, n, duration), duration


def staged_refinement():
    case = "false_accept371451"
    x, source = read_source(case, "initial")
    truth, y, duration = target(case)
    stages = []
    for budget in (250, 750):
        start = time.perf_counter()
        candidate, cost, detail = polish_extended(x, y, max_nfev=budget)
        x = candidate
        stages.append(dict(budget=budget, seconds=time.perf_counter()-start,
                           full_mse=cost, detail=detail,
                           max_native_error=float(np.max(abs(x-truth))),
                           parameters=x.tolist()))
        # Exactly the proposed data-only extension condition.
        if detail["nfev"] < budget or cost <= 1e-20:
            break
    report = dict(case=case, cohort="development", source=source,
                  truth_usage="observation generation and scoring only",
                  decision="extend only after evaluation cap and full_mse > 1e-20",
                  stages=stages, total_nfev=sum(s["detail"]["nfev"] for s in stages),
                  recovered=bool(np.max(abs(x-truth)) < .001),
                  final_physical_assessments=[assess18(x, y, eta=eta, certify=False)
                                              for eta in ETAS])
    (HERE / "staged_refinement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**report, "stages": [{k: v for k, v in s.items() if k != "parameters"}
                                            for s in stages]}), flush=True)


def checks(certify, controls):
    name = "recovery_certified_checks.jsonl" if certify else "recovery_physical_checks.jsonl"
    with (HERE / name).open("w", encoding="utf-8") as output:
        for case in controls:
            method = "extended1000" if case == "false_accept371451" else "extended250"
            x, source = read_source(case, method)
            initial, initial_source = read_source(case, "initial")
            truth, y, duration = target(case)
            for eta in ETAS:
                start = time.perf_counter()
                assessment = assess18(x, y, eta=eta, time_limit=duration, certify=certify)
                truth_assessment = assess18(truth, y, eta=eta, time_limit=duration, certify=False)
                initial_assessment = assess18(initial, y, eta=eta, time_limit=duration, certify=False)
                assert assessment["physical_branch"]["status"] == "certified", (case, eta, assessment)
                assert assessment["compatibility"]["status"] == "proved_compatible", (case, eta, assessment)
                assert initial_assessment["compatibility"]["status"] == "proved_incompatible", (case, eta, initial_assessment)
                assert assessment["global_accuracy"] == "unresolved"
                local = assessment["local_certificate"]
                score = dict(max_native_error=float(np.max(abs(x-truth))),
                             truth_compatibility=truth_assessment["compatibility"],
                             truth_physical_branch=truth_assessment["physical_branch"],
                             truth_in_local_box=None, bound_covers_actual_error=None)
                if local["status"] == "certified":
                    lower, upper = np.array(local["box_lower"]), np.array(local["box_upper"])
                    bounds = np.array(local["native_error_bounds"])
                    score.update(truth_in_local_box=bool(np.all((truth >= lower) & (truth <= upper))),
                                 bound_covers_actual_error=bool(np.all(abs(x-truth) <= bounds)))
                    # A certificate is conditional; enforce coverage only if the
                    # generated truth satisfies its stated box and data premises.
                    if score["truth_in_local_box"] and score["truth_compatibility"]["status"] == "proved_compatible":
                        assert score["bound_covers_actual_error"], (case, eta, score)
                report = dict(case=case, eta=eta, cohort="development", source=source,
                              initial_source=initial_source, initial_assessment=initial_assessment,
                              truth_usage="observation generation and scoring only",
                              seconds=time.perf_counter()-start,
                              assessment=assessment, scoring=score)
                output.write(json.dumps(report)+"\n"); output.flush()
                print(json.dumps(dict(case=case, eta=eta, seconds=report["seconds"],
                      physical=assessment["physical_branch"],
                      compatibility=assessment["compatibility"],
                      local_status=local["status"],
                      within_tolerance=local.get("within_requested_tolerance"),
                      max_native_bound=max(local["native_error_bounds"]) if local.get("native_error_bounds") else None,
                      scoring=score)), flush=True)


def summarize():
    evidence = HERE / "recovery_certified_checks.jsonl"
    rows = list(map(json.loads, evidence.read_text().splitlines()))
    assert len(rows) == len(CONTROLS) * len(ETAS), "Incomplete certificate control run"
    summary = []
    for row in rows:
        a, s = row["assessment"], row["scoring"]
        local = a["local_certificate"]
        assert a["physical_branch"]["status"] == "certified"
        assert a["compatibility"]["status"] == "proved_compatible"
        assert row["initial_assessment"]["compatibility"]["status"] == "proved_incompatible"
        assert a["global_accuracy"] == "unresolved"
        if local["status"] == "certified" and s["truth_in_local_box"]:
            assert s["bound_covers_actual_error"]
        summary.append(dict(case=row["case"], eta=row["eta"],
                            samples=a["grid"]["n_samples"], seconds=row["seconds"],
                            local_status=local["status"],
                            within_tolerance=local.get("within_requested_tolerance"),
                            max_native_bound=max(local["native_error_bounds"]) if local.get("native_error_bounds") else None,
                            max_native_error=s["max_native_error"],
                            truth_in_local_box=s["truth_in_local_box"],
                            bound_coverage=s["bound_covers_actual_error"]))
    paths = [Path(__file__), HERE / "agent_completion/polish_probe.py",
             ROOT / "risley_lattice/recover.py", ROOT / "risley_lattice/certify_det2.py",
             ROOT / "risley_lattice/fmodel.py", ROOT / "risley_lattice/precision.py",
             evidence, HERE / "recovery_physical_checks.jsonl", HERE / "staged_refinement.json"]
    manifest = dict(
        runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
        cohort="development controls selected from prior known defects; not held-out performance evidence",
        scope="sampled independent-axis model; local error bounds conditional on truth in certified box; global accuracy unresolved",
        all_initial_estimates_incompatible=True, all_refined_estimates_compatible=True,
        all_refined_sampled_physical_branches_certified=True,
        source_snapshot_time_utc=datetime.now(timezone.utc).isoformat(),
        source_snapshot_note="Hashes taken at summary creation after validation, not an archived process image",
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        checks=summary)
    (HERE / "recovery_validation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--certify", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--controls", nargs="+", choices=CONTROLS, default=CONTROLS)
    args = ap.parse_args()
    if args.summarize:
        summarize()
    elif args.stage:
        staged_refinement()
    else:
        checks(args.certify, args.controls)
