"""Bounded, truth-blind refinement of pre-existing fitted candidates.

Truth is used only to generate each target and score the final result.
No production files are modified. Run one named case at a time.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice.model import LO, HI, RG, canon, case_at, vec2pat
from risley_lattice.solve import solve18, trf
from risley_lattice.precision import polish_precision, polish_extended
from risley_lattice.separable import trf_separable


def ben(i):
    rng = np.random.default_rng([20261007, i])
    v = LO + RG * rng.random(18)
    for j in range(3):
        if abs(v[j]) < .15:
            v[j] = np.copysign(.15, v[j])
    strong = int(rng.integers(3))
    sign = rng.choice([-1., 1.], 3)
    mag = rng.uniform(.3, 1., 3)
    mag[strong] = rng.choice([6., 12.])
    v[3:6] = sign * mag
    return canon(v)


def run(case):
    out = Path(__file__).with_name(case + ".jsonl")
    if case == "g1_214731":
        truth = case_at(214731)
        target = vec2pat(truth, 1600, 80.)
        rows = [json.loads(line)
                for p in (ROOT / "experiments/meeting_oct6/out/regress_windows_2026_10_23").glob("r*.jsonl")
                for line in p.read_text().splitlines()]
        saved = next(r for r in rows if r["kind"] == "g1")
        x = np.array(saved["x"])
        initial_seconds = 0.
    elif case == "ben90":
        truth = ben(90)
        target = vec2pat(truth)
        start = time.perf_counter()
        x, _, how, info = solve18(target)
        initial_seconds = time.perf_counter() - start
    elif case == "false_accept371451":
        truth = case_at(371451)
        target = vec2pat(truth)
        jobs = json.loads((ROOT / "experiments/meeting_oct6/run_logs/warm/jobs.json").read_text())["jobs"]
        saved = next(job for job in jobs if job["case"] == 371451)
        x = np.array(saved["steps"][0]["x0"])
        initial_seconds = 0.
    else:
        raise ValueError(case)
    with out.open("w", encoding="utf-8") as f:
        def record(method, candidate, seconds, **extra):
            residual = vec2pat(candidate, len(target), len(target)*.05) - target
            row = dict(case=case, method=method, seconds=seconds,
                       mse=float(np.mean(residual**2)),
                       max_residual=float(np.max(abs(residual))),
                       max_native_error=float(np.max(abs(candidate-truth))),
                       x=candidate.tolist(), **extra)
            f.write(json.dumps(row) + "\n"); f.flush()
            print(json.dumps({k: v for k, v in row.items() if k != "x"}), flush=True)
        record("initial", x, initial_seconds)
        mask = np.ones(target.size, dtype=bool)
        methods = (
            ("precision80", lambda: polish_precision(x, target, max_steps=80)),
            ("separable250", lambda: (*trf_separable(x, target.ravel(), mask, LO, HI, max_nfev=250), {})),
            ("extended250", lambda: polish_extended(x, target, max_nfev=250)),
        )
        if case == "false_accept371451":
            methods += (("extended1000", lambda: polish_extended(x, target, max_nfev=1000)),)
        for method, fn in methods:
            start = time.perf_counter()
            try:
                candidate, _, detail = fn()
                record(method, candidate, time.perf_counter() - start,
                       iterations=len(detail.get("iterations", [])), nfev=detail.get("nfev"))
            except Exception as exc:
                row = dict(case=case, method=method, error=repr(exc), seconds=time.perf_counter()-start)
                f.write(json.dumps(row)+"\n"); f.flush(); print(json.dumps(row), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("g1_214731", "ben90", "false_accept371451"))
    run(ap.parse_args().case)
