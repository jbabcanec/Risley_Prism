"""Bounded development checks for actual-record ambiguity discovery.

Targets come from the unchanged generators; initial estimates are saved blind
fits from the prior solver validation. Truth does not initialize the search.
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
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if "--local-deps" in sys.argv:
    sys.path.insert(0, str(ROOT / ".codex-deps"))
sys.path.insert(0, str(ROOT / "experiments/solver_finish_2026_11_01/agent_completion"))
import numpy as np
import scipy
from polish_probe import ben
from risley_lattice.model import case_at, vec2pat
from risley_lattice.ambiguity import certify_pair
from risley_lattice.ambiguity_search import find_actual_ambiguity


def fixture(name):
    source = ROOT / "experiments/solver_finish_2026_11_01/agent_completion" / (name + ".jsonl")
    raw = source.read_bytes()
    method = "extended1000" if name == "false_accept371451" else "extended250"
    row = next(r for r in map(json.loads, raw.decode().splitlines()) if r["method"] == method)
    x = np.array(row["x"])
    if name == "g1_214731":
        truth, n, duration = case_at(214731), 1600, 80.
    elif name == "ben90":
        truth, n, duration = ben(90), 200, 10.
    else:
        truth, n, duration = case_at(371451), 200, 10.
    return x, vec2pat(truth, n, duration), duration, dict(
        path=str(source.relative_to(ROOT)), sha256=hashlib.sha256(raw).hexdigest(), method=method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("false_accept371451", "ben90", "g1_214731"))
    ap.add_argument("--eta", type=float, required=True)
    ap.add_argument("--seconds", type=float, default=20.)
    ap.add_argument("--clock", choices=("binary64_arange", "ideal_k_over_20"), default="binary64_arange")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--local-deps", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError("Completed evidence is not overwritten")
    x, y, duration, source = fixture(args.case)
    discovery_seconds = None
    if args.blind:
        from risley_lattice.recover import recover18
        start = time.perf_counter()
        discovered = recover18(y, eta=args.eta, certify=False)
        discovery_seconds = time.perf_counter() - start
        assert discovered.get("parameters") is not None
        x = np.array(discovered["parameters"])
        source = dict(method="fresh_blind_recover18", route=discovered["route"],
                      previous_fit_not_used=True)
    result = find_actual_ambiguity(x, y, eta=args.eta, time_limit=duration,
                                   max_seconds=args.seconds, clock=args.clock)
    replay = None
    if result["status"] == "proved_unrecoverable":
        a, b = map(np.array, result["endpoints"])
        def replay_pair(record):
            if args.clock == "ideal_k_over_20":
                from risley_lattice.decision_clock import certify_actual_pair_ideal
                return certify_actual_pair_ideal(a, b, record, eta=args.eta, tolerance=.001)
            return certify_pair(a, b, n_points=len(y), time_limit=duration,
                                pattern=record, eta=args.eta, tolerance=np.full(18, .001))
        replay = replay_pair(y)
        assert replay["actual_accuracy_impossible"]
        assert replay["retained_samples"] == len(y)
        # Same endpoints can fit a common synthetic midpoint without fitting
        # an unrelated actual observation. The two claims must stay separate.
        displaced = replay_pair(y + 4*args.eta)
        if args.clock == "binary64_arange":
            assert displaced["ambiguous_common_observation"]
        assert not displaced["actual_accuracy_impossible"]
        replay = dict(actual_accuracy_impossible=True, all_samples=True,
                      displaced_record_refused=True,
                      coordinate_floors=np.asarray(replay["coordinate_floors"]).tolist())
    timeout = find_actual_ambiguity(x, y, eta=args.eta, time_limit=duration,
                                    max_seconds=1e-12, clock=args.clock)
    assert timeout["status"] == "unresolved"
    report = dict(case=args.case, cohort="development", initial_source=source,
                  truth_usage="generator only; no truth enters candidate construction",
                  runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
                  discovery_seconds=discovery_seconds,
                  inputs=dict(estimate=x.tolist(), pattern=y.tolist(), time_limit=duration,
                              eta=args.eta, tolerance=.001, clock=args.clock),
                  result=result, replay=replay, timeout_is_unresolved=True,
                  decision_clock_sha256=hashlib.sha256((ROOT / "risley_lattice/decision_clock.py").read_bytes()).hexdigest()
                    if args.clock == "ideal_k_over_20" else None,
                  module_sha256=hashlib.sha256((ROOT / "risley_lattice/ambiguity_search.py").read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(case=args.case, eta=args.eta, status=result["status"],
          reason=result["reason"], seconds=result["seconds"], discovery_seconds=discovery_seconds,
          trials=len(result["trials"]), coordinates=result.get("offending_coordinates"),
          actual_observation_eta=result.get("proof", {}).get("actual_observation_eta"),
          replay=replay)), flush=True)


if __name__ == "__main__":
    main()
