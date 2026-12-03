"""Isolated, matched exact-backend comparisons; UNKNOWN never excludes a set.

The worker emits phase records before potentially expensive work, so an
external wall timeout retains the location of the unfinished computation.
No generator truth, candidate point, local box, or projection is read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
DEFAULT_RECORD = HERE.parents[1] / "continuation_2026_10_13/roundtrip_demo/scan_input.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(value):
    print(json.dumps(value, sort_keys=True), flush=True)


def free_constants(z3, expression):
    pending, visited, found = [expression], set(), {}
    quantified = 0
    while pending:
        value = pending.pop()
        if value.get_id() in visited:
            continue
        visited.add(value.get_id())
        if z3.is_quantifier(value):
            quantified += 1
            pending.append(value.body())
        elif z3.is_app(value):
            if value.decl().kind() == z3.Z3_OP_UNINTERPRETED and not value.num_args():
                found[str(value)] = value
            pending.extend(value.children())
    return found, quantified


def worker(args):
    start = time.perf_counter()
    emit({"event": "phase", "phase": "import", "elapsed_seconds": 0})
    import compiler
    z3 = compiler.z3
    z3.set_param("memory_max_size", args.memory_mb)
    emit({"event": "phase", "phase": "build", "elapsed_seconds": time.perf_counter()-start})
    record = compiler.load_record(args.record)
    indices = None if args.samples == "all" else [int(k) for k in args.samples.split(",")]
    problem = compiler.build_problem(record, variant=args.variant,
                                     sample_indices=indices, radix=16)
    if args.compact:
        emit({"event": "phase", "phase": "eliminate_definitions", "elapsed_seconds": time.perf_counter()-start})
        from compact import eliminate_definitions
        problem = eliminate_definitions(problem)
    built = time.perf_counter()
    constraints = list(problem.constraints)
    conjunction = z3.And(*constraints)
    free, quantified = free_constants(z3, conjunction)
    if quantified:
        raise AssertionError("compiler must expose a quantifier-free exact graph")
    metadata = dict(problem.metadata)
    metadata.update(compiler.ast_metrics(problem))
    common = {
        "variant": args.variant, "mode": args.mode, "samples": args.samples,
        "compact_definitions": args.compact,
        "record_sha256": digest(args.record), "build_seconds": built-start,
        "solver_timeout_ms": args.timeout_ms, "solver_memory_limit_mb": args.memory_mb,
        "solver_ordering": args.ordering if args.mode == "feasibility" else "qe_internal",
        "backend_version": z3.get_full_version(), "metadata": metadata,
        "actual_free_real_count": sum(v.sort().kind() == z3.Z3_REAL_SORT for v in free.values()),
        "actual_free_bool_count": sum(v.sort().kind() == z3.Z3_BOOL_SORT for v in free.values()),
        "no_truth_or_candidate_inputs": True,
        "status_semantics": "SAT is nonemptiness only; UNSAT excludes exactly the queried set; UNKNOWN excludes nothing.",
    }
    emit({"event": "built", **common})
    solve_start = time.perf_counter()
    emit({"event": "phase", "phase": args.mode, "elapsed_seconds": solve_start-start})
    if args.mode == "feasibility":
        solver = problem.solver(timeout_ms=args.timeout_ms, memory_mb=args.memory_mb,
                                ordering=args.ordering)
        status = solver.check()
        outcome = {"status": str(status), "complete_decision": status in (z3.sat, z3.unsat)}
        outcome["statistics"] = {key: solver.statistics().get_key_value(key)
                                 for key in solver.statistics().keys()}
        if status == z3.unknown:
            outcome["reason"] = solver.reason_unknown()
        elif status == z3.sat:
            model = solver.model()
            # Save algebraic root objects exactly; decimal display is not evidence.
            outcome["model_exact_smt2"] = model.sexpr()
            outcome["all_assertions_true_in_model"] = all(
                z3.is_true(model.eval(row, model_completion=True)) for row in constraints)
    else:
        # This measures actual existential projection onto the full gap
        # coordinate, not the runtime of generating a quantified formula.
        gap = free.get("g")
        if gap is None:
            gap = free.get("gap")
        if gap is None:
            raise KeyError("compiler gap coordinate must be named g or gap")
        eliminated = [value for name, value in free.items() if name != str(gap)]
        goal = z3.Goal()
        goal.add(z3.Exists(eliminated, conjunction))
        tactic = z3.TryFor(z3.With(z3.Tactic("qe"), qe_nonlinear=True), args.timeout_ms)
        try:
            result = tactic(goal)
            projected = z3.Or(*(subgoal.as_expr() for subgoal in result))
            remaining_free, remaining_quantifiers = free_constants(z3, projected)
            complete = (remaining_quantifiers == 0 and set(remaining_free) <= {str(gap)}
                        and all(subgoal.precision() == z3.Z3_GOAL_PRECISE for subgoal in result))
            outcome = {"status": "eliminated" if complete else "unknown",
                       "complete_projection": complete,
                       "remaining_quantifiers": remaining_quantifiers,
                       "remaining_free_names": sorted(remaining_free),
                       "projected_formula_smt2": projected.sexpr() if complete else None}
            if not complete:
                outcome["reason"] = "backend left a quantified or imprecise residual; original set remains unresolved"
        except z3.Z3Exception as exc:
            outcome = {"status": "unknown", "complete_projection": False,
                       "reason": str(exc)}
    outcome.update(common)
    outcome.update(solve_seconds=time.perf_counter()-solve_start,
                   worker_total_seconds=time.perf_counter()-start)
    emit({"event": "result", **outcome})


def run_child(args, job, output):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
               "--record", str(Path(args.record).resolve()), "--variant", job["variant"],
               "--mode", job["mode"], "--samples", args.samples,
               "--ordering", args.ordering,
               "--timeout-ms", str(args.timeout_ms), "--memory-mb", str(args.memory_mb)]
    if args.compact:
        command.append("--compact")
    events, errors = [], []
    started = time.perf_counter()
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, encoding="utf-8", errors="replace")

    def collect(stream, destination, parse):
        for line in stream:
            if parse:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    destination.append({"event": "unparsed", "text": line.rstrip()})
                else:
                    destination.append(value)
                    if value.get("event") == "phase":
                        emit({"job": job, **value})
            else:
                destination.append(line.rstrip())

    threads = [threading.Thread(target=collect, args=(child.stdout, events, True), daemon=True),
               threading.Thread(target=collect, args=(child.stderr, errors, False), daemon=True)]
    for thread in threads:
        thread.start()
    timed_out = False
    try:
        child.wait(timeout=args.hard_wall_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.kill()
        child.wait()
    for thread in threads:
        thread.join(timeout=5)
    result = next((event for event in reversed(events) if event.get("event") == "result"), None)
    if result is None:
        result = {"status": "unknown" if timed_out else "error",
                  "reason": "external wall timeout" if timed_out else "worker exited without result",
                  "last_phase": next((event.get("phase") for event in reversed(events)
                                      if event.get("event") == "phase"), None)}
    report = {"job": job, "result": result, "events": events, "stderr": errors,
              "process_exit_code": child.returncode, "external_wall_timeout": timed_out,
              "parent_wall_seconds": time.perf_counter()-started,
              "hard_wall_seconds": args.hard_wall_seconds}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    emit({"job": job, "status": result["status"],
          "parent_wall_seconds": report["parent_wall_seconds"], "saved": str(output)})
    return report


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        raise FileExistsError("Choose a fresh output directory to preserve the earlier benchmark")
    variants = args.variant_order.split(",")
    modes = args.modes.split(",")
    jobs = [{"mode": mode, "variant": variant, "replicate": rep}
            for rep in range(args.repeats) for mode in modes
            for variant in (variants if rep % 2 == 0 else list(reversed(variants)))]
    plan = {"record": str(Path(args.record).resolve()), "record_sha256": digest(args.record),
            "samples": args.samples, "jobs": jobs, "solver_timeout_ms": args.timeout_ms,
            "hard_wall_seconds": args.hard_wall_seconds, "memory_mb": args.memory_mb,
            "ordering": args.ordering,
            "compact_definitions": args.compact,
            "interpretation": "Full200 input is primary. Any explicitly selected sample subset is diagnostic only. No unresolved query is treated as exclusion.",
            "source_sha256": {name: digest(HERE/name) for name in ("compiler.py", "benchmark.py", "compact.py")}}
    archive = out / "source_snapshot"
    archive.mkdir()
    for name in plan["source_sha256"]:
        shutil.copyfile(HERE/name, archive/name)
    (out/"plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    reports = []
    for job in jobs:
        target = out / f'{job["mode"]}_{job["variant"]}_{job["replicate"]}.json'
        reports.append(run_child(args, job, target))
    (out/"results.json").write_text(json.dumps({"plan": plan, "runs": reports}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--record", default=str(DEFAULT_RECORD))
    parser.add_argument("--variant", choices=("direct", "lifted"), default="direct")
    parser.add_argument("--mode", choices=("feasibility", "project_gap"), default="feasibility")
    parser.add_argument("--ordering", choices=("default", "giant_first"), default="default")
    parser.add_argument("--samples", default="all")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--timeout-ms", type=int, default=15000)
    parser.add_argument("--memory-mb", type=int, default=768)
    parser.add_argument("--hard-wall-seconds", type=float, default=60)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--variant-order", default="direct,lifted")
    parser.add_argument("--modes", default="feasibility,project_gap")
    parser.add_argument("--output", default=str(HERE/"full200_benchmark"))
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        main(options)
