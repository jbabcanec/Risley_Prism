"""Any Refinement decides whether one coupled scanner fits a finite timed workpiece."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from fractions import Fraction as Q
from itertools import count
from pathlib import Path
from time import monotonic, sleep

# Certificate coefficients and exact decimal records may exceed Python's
# optional 4300-digit text-conversion limit. This also covers imported API use.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path[:0] = [str(HERE), str(FULL18 / "feasibility_2026_11_18"), str(FULL18 / "global_2026_11_18")]
sys.path.insert(0, str(FULL18 / "practical_2026_11_18"))
sys.path.insert(0, str(FULL18 / "phase3_2026_11_18"))
sys.path.insert(0, str(FULL18 / "realistic_yes_2026_11_18"))
sys.path.insert(0, str(FULL18 / "yes_guarantee_2026_11_18"))
sys.path.insert(0, str(FULL18 / "clock_recovery_2026_11_19"))
from algebraic_witness import approximate_chart, evaluate, verify_yes, yes_search_steps
from impossibility_checks import flat_prediction, flat_witness, support_check
from nonexistence import no_search_steps, verify_no
from optical_graph import NATIVE, build_graph, cap_descriptors, exact
from positive_radius import U, check_prior_inequalities, return_constant

MODEL = "coupled_vector_snell_three_prism"
CLOCK20 = tuple(Q(k, 20) for k in range(200))


def normalize(times, pairs, epsilon):
    if isinstance(times, (str, bytes)) or isinstance(pairs, (str, bytes)):
        raise ValueError("supply a sequence of times and a sequence of planar positions")
    times = tuple(map(exact, times))
    pairs = tuple(pairs)
    if any(isinstance(p, (str, bytes)) for p in pairs):
        raise ValueError("each planar position must be an [x,y] pair")
    pairs = tuple(tuple(map(exact, p)) for p in pairs)
    epsilon = exact(epsilon)
    if len(times) != len(pairs) or any(len(p) != 2 for p in pairs) or epsilon < 0:
        raise ValueError("expected matching timestamps and planar positions, with nonnegative epsilon")
    return times, pairs, epsilon


def read_workpiece(path, epsilon=None, *, extra_models=()):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_float=Q)
    if not isinstance(data, dict) or data.get("model") not in (
            None, MODEL, "Exact coupled full-vector Snell, three ordered prisms", *extra_models):
        raise ValueError("expected a coupled three-prism workpiece object")
    if "samples" in data:
        rows = data["samples"]
        times = [r["time_exact"] for r in rows]
        pairs = [(r["x"], r["y"]) for r in rows]
    else:
        times, pairs = data["timestamps"], data["observations"]
    if not isinstance(times, (list, tuple)) or not isinstance(pairs, (list, tuple)):
        raise ValueError("timestamps and observations must be arrays")
    if any(not isinstance(p, (list, tuple)) for p in pairs):
        raise ValueError("each screen position must be an [x,y] pair")
    if epsilon is None:
        epsilon = data.get("observation_error_per_coordinate_exact", data.get("epsilon"))
        if epsilon is None:
            raise ValueError("supply --epsilon or an allowance in the workpiece")
    return normalize(times, pairs, epsilon)


def payload(times, pairs, epsilon):
    return [[str(t), str(x), str(y)] for t, (x, y) in zip(times, pairs, strict=True)], str(epsilon)


def header(times, pairs, epsilon):
    encoded = json.dumps(payload(times, pairs, epsilon), separators=(",", ":")).encode("ascii")
    return {"model": MODEL, "samples": len(times), "epsilon": str(epsilon),
            "timed_workpiece_sha256": hashlib.sha256(encoded).hexdigest()}


def within_cap(x, spec):
    x = abs(x)
    if x <= spec.lower or x >= spec.upper:
        return x <= spec.lower
    # The validated isolator contains one simple root of Re((1+i*x)^q).
    return evaluate(spec.polynomial, x)*evaluate(spec.polynomial, spec.lower) >= 0


def flat_result(pairs, eps, chart):
    if not isinstance(chart, dict) or set(chart) != set(NATIVE):
        return None
    c = {k: exact(v) for k, v in chart.items()}
    caps = cap_descriptors()
    for j in (1, 2, 3):
        if (c[f"r{j}"] or not Q(13,10) <= c[f"n{j}"] <= Q(9,5)
                or not within_cap(c[f"p{j}"], caps["phase_half"])
                or not within_cap(c[f"v{j}"], caps["speed_step"])):
            return None
    if (not 2 <= c["g"] <= 15 or not 50 <= c["d"] <= 200
            or any(abs(c[k]) > 5 for k in ("bx", "by"))
            or any(not within_cap(c[k], caps["beam"]) for k in ("tx", "ty"))):
        return None
    position = flat_prediction(c)
    if position is None:
        return None
    error = max((abs(v-a) for p in pairs for v, a in zip(p, position)), default=Q(0))
    if error > eps:
        return None
    chart = {k: str(v) for k, v in c.items()}
    from decision_backend import native_display
    return {"status":"YES", "chart":chart, "scanner_native_approximate":native_display(chart),
            "max_component_error_upper":str(error),
            "certificate":{"kind":"rational_flat_stack", "chart":chart}}


def close_time_proof(times, pairs, eps, i, j):
    if i == j or not (0 <= i < len(times) and 0 <= j < len(times)):
        return None
    if any(sum((abs(v)+eps)**2 for v in pairs[k]) > 81 for k in (i,j)):
        return None
    # Norm of the change of each rotating face slope is bounded by arc length.
    delta = 2*Q(22,7)*Q(7,2)*U*abs(times[i]-times[j])
    if delta > Q(1,100):
        return None
    measured = max(abs(a-b) for a,b in zip(pairs[i], pairs[j])) - 2*eps
    if measured <= 0:
        return None
    check_prior_inequalities()
    upper = return_constant()*delta
    if measured > upper:
        return {"kind":"short_time_motion", "rows":[i,j], "motion_upper":str(upper),
                "required_motion_lower":str(measured)}
    return None


def repeated_conflict(times, pairs, eps):
    extrema = {}
    for i, (t, p) in enumerate(zip(times, pairs)):
        for axis, v in enumerate(p):
            key = t, axis
            lo, hi = extrema.get(key, (i, i))
            if v-pairs[lo][axis] > 2*eps:
                return [lo, i]
            if pairs[hi][axis]-v > 2*eps:
                return [hi, i]
            extrema[key] = (i if v < pairs[lo][axis] else lo, i if v > pairs[hi][axis] else hi)
    return None


def graph_on_rows(times, pairs, eps, rows):
    if not isinstance(rows, list) or not rows or len(set(rows)) != len(rows) or any(
            type(i) is not int or not 0 <= i < len(times) for i in rows):
        raise ValueError("invalid proof row indices")
    return build_graph([times[i] for i in rows], [pairs[i] for i in rows], eps)


def no_result(proof, rows):
    return {"status":"NO", "certificate":{"kind":"polynomial_contradiction",
                                         "rows":rows, "identity":proof}}


def algebraic_result(graph, proof, epsilon):
    from decision_backend import native_display
    if proof["kind"] == "primitive_element_v1":
        coordinate_polys = {k: proof["coordinates"].get(k, []) for k in graph.native}
        chart = {"polynomial":proof["polynomial"], "interval":proof["interval"],
                 "coordinate_polynomials":coordinate_polys}
        display = native_display(approximate_chart(proof, graph.native))
    else:
        chart = {k: proof["values"][k] for k in graph.native}
        display = native_display(chart)
    return {"status":"YES", "certificate":proof, "chart_exact":chart,
            "max_component_error_upper":str(epsilon), "scanner_native_approximate":display}


def proof_race(graph, pollers=(), subgraph_for_rows=None):
    """Each advance is finite. A subset can prove NO; YES uses the full graph."""
    searches = [("YES", None, yes_search_steps(graph)), ("NO", None, no_search_steps(graph))]
    pending = [poll for poll in pollers if poll is not None]
    for turn in count():
        if pending and turn % 128 == 0:
            for poll in pending[:]:
                result = poll()
                if result is None:
                    continue
                pending.remove(poll)
                if result.get("status") == "YES":
                    from decision_backend import verify_algebraic_model
                    if verify_algebraic_model(graph, result["certificate"]):
                        return "YES", None, result["certificate"]
                if result.get("status") == "UNSAT_HINT" and subgraph_for_rows:
                    rows = result["active_rows"]
                    subgraph = subgraph_for_rows(rows)
                    if subgraph is not None:
                        searches.append(("NO", rows, no_search_steps(subgraph)))
        for status, rows, steps in searches:
            proof = next(steps)
            if proof is not None:
                return status, rows, proof


def clock_result(pairs, eps, chart):
    from witness import check
    tested = check(pairs, eps, chart)
    if tested["status"] == "YES":
        return {k:v for k,v in tested.items() if k not in ("observations_sha256", "model", "epsilon")} | {
            "certificate":{"kind":"verified_clock20_chart", "chart":tested["chart"]}}
    return None


def worker_command(mode):
    command = [sys.executable, "-B"]
    if sys.flags.no_site:
        command.append("-S")
    return command + [str(HERE/"decide_workpiece.py"), "--worker", mode]


@contextmanager
def background_worker(mode, times, pairs, eps, seconds=None):
    """A native library call or a large algebraic lift cannot delay the proof race."""
    rows, tol = payload(times, pairs, eps)
    with tempfile.TemporaryFile("w+b") as source, tempfile.TemporaryFile("w+b") as sink:
        source.write(json.dumps([rows, tol, seconds]).encode("ascii"))
        source.seek(0)
        try:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
            proc = subprocess.Popen(worker_command(mode), stdin=source, stdout=sink,
                                    stderr=subprocess.DEVNULL, env=env)
        except OSError:
            yield None
            return
        deadline = None if seconds is None else monotonic()+seconds
        def poll():
            if proc.poll() is None:
                if deadline is not None and monotonic() >= deadline:
                    proc.kill()
                    proc.wait()
                    return {}
                return None
            if proc.returncode == 0:
                sink.seek(0)
                try:
                    return json.load(sink)
                except ValueError:
                    pass
            return {}
        try:
            yield poll
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def run_worker(mode):
    rows, eps, seconds = json.load(sys.stdin)
    times, pairs, eps = normalize([r[0] for r in rows], [r[1:] for r in rows], eps)
    if mode == "fit":
        from solve_workpiece import bounded_solve
        result = bounded_solve(pairs, eps)
    elif mode == "bench":
        candidate = _bench_proposal(times, pairs, eps)
        result = {"chart": candidate} if candidate else {}
    elif mode == "clock_phase":
        checked = _clock_phase_result(times, pairs, eps)
        result = {"chart": checked["chart"]} if checked else {}
    elif mode in ("geometry", "boundary", "grouped", "short_arc", "bounded_arc"):
        if mode == "geometry":
            from geometry_fiber import propose
            candidate = propose(pairs,eps)
        elif mode == "short_arc":
            from slow_arc import propose
            candidate = propose(pairs,eps,times=times)
        elif mode == "bounded_arc":
            from mixed_band import propose
            candidate = propose(pairs,eps,times=times)
        else:
            from boundary_fit import propose
            from time_groups import grouped_proposal_input
            samples = (pairs,eps) if mode == "boundary" else grouped_proposal_input(times,pairs,eps)
            candidate = propose(samples[0],samples[1],times=times) if samples else None
        result = {"chart":candidate} if candidate else {}
    elif mode == "native":
        from native_search import native_worker
        result = native_worker(times, pairs, eps)
    elif mode == "exact":
        from decision_backend import try_decision
        budget = 20 if seconds is None else seconds
        active_rows = None
        while True:
            result = try_decision(times, pairs, eps, budget, active_rows=active_rows)
            if result["status"] != "PENDING" or seconds is not None:
                break
            active_rows = result["active_rows"]
            budget = min(3*budget, 7*24*3600)
    else:
        raise ValueError("unknown worker mode")
    print(json.dumps(result, allow_nan=False))


def find_timed_witness(times,pairs,eps,seconds,*,phase3=True,bench_only=False):
    """Race independent observation-only proposals and certify on the original rows."""
    from time_groups import grouped_proposal_input
    from timed_trace import timed_result
    order = sorted(range(len(times)),key=times.__getitem__)
    ordered_times = tuple(times[i] for i in order)
    ordered_pairs = tuple(pairs[i] for i in order)
    regular = ordered_times == CLOCK20
    distinct_times = len(set(ordered_times))
    modes = ["bench"] if phase3 and eps > 0 and distinct_times >= 8 else []
    if phase3 and eps > 0 and _sparse_clock(ordered_times):
        modes.append("clock_phase")
    if not bench_only and len(times) == len(CLOCK20):
        modes.append("boundary")
        if phase3 and eps > 0 and distinct_times == len(times):
            modes.append("short_arc")
        if phase3 and eps > 0 and distinct_times >= 32:
            modes.append("bounded_arc")
        if regular:
            modes.append("geometry")
        if grouped_proposal_input(ordered_times,ordered_pairs,eps) is not None:
            modes.append("grouped")
    if not modes:
        return None
    start = monotonic()
    deadline = start+seconds
    legacy_launched = bench_only or not regular
    with ExitStack() as children:
        def launch(mode):
            return children.enter_context(background_worker(mode,ordered_times,ordered_pairs,eps,seconds))
        polls = [p for mode in modes if (p := launch(mode)) is not None]
        while monotonic() < deadline and (polls or not legacy_launched):
            if not legacy_launched and (not polls or monotonic()-start >= min(3,seconds/3)):
                legacy_launched = True
                p = launch("fit")
                if p is not None:
                    polls.append(p)
            for poll in polls[:]:
                result = poll()
                if result is None:
                    continue
                polls.remove(poll)
                chart = result.get("chart")
                if chart:
                    from mixed_replay import mixed_result
                    checked = timed_result(times,pairs,eps,chart) or mixed_result(
                        times,pairs,eps,chart,exact_fallback=False)
                    if checked:
                        return checked
                    if times == CLOCK20 and (checked := clock_result(pairs,eps,chart)):
                        return checked
            if polls:
                sleep(.02)
    return None


# Kept for callers of the original fixed-length proposal interface.
find_200_witness = find_timed_witness


def _sparse_clock(times):
    distinct = sorted(set(times))
    return len(distinct) >= 10 and (distinct[-1]-distinct[0])*7 > len(distinct)-1


def _clock_phase_result(times, pairs, eps):
    """Fit freely varying glass and replay the original full18 prior at epoch zero."""
    from timed_trace import timed_result
    from mixed_replay import mixed_result
    try:
        from phase_lift import proposed_charts, proposed_wide
    except ImportError:
        return None
    for propose in (proposed_charts,proposed_wide):
        try:
            for chart in propose(times, pairs, eps, "full18"):
                checked = timed_result(times, pairs, eps, chart) or mixed_result(
                    times, pairs, eps, chart, exact_fallback=False)
                if checked:
                    return checked
        except (ImportError, ValueError, ArithmeticError, RuntimeError):
            continue
    return None


def _bench_proposal(times, pairs, eps):
    # Numerical discovery is optional. A failed proposal supplies no evidence
    # about the existence of another physical scanner.
    try:
        from fast_yes import propose
        return propose(times, pairs, eps)
    except (ImportError, ValueError, ArithmeticError, RuntimeError):
        return None


def quick_yes(times, pairs, epsilon, *, fit_seconds=None):
    """Find and certify a bench witness, or return None. A budget runs discovery in a worker.

    The default runs in the current process so repeated queries reuse numerical
    imports. Certificate replay covers every original row after discovery.
    """
    if fit_seconds is not None and (isinstance(fit_seconds, bool) or not math.isfinite(fit_seconds) or fit_seconds < 0):
        raise ValueError("proposal time must be finite and nonnegative")
    times, pairs, eps = normalize(times, pairs, epsilon)
    flat = flat_witness(pairs or [(Q(0), Q(0))], eps)
    if flat and (result := flat_result(pairs, eps, flat["chart"])):
        return header(times, pairs, eps) | result
    if eps > 0 and len(set(times)) >= 8:
        if fit_seconds is None:
            if _sparse_clock(times) and (result := _clock_phase_result(times, pairs, eps)):
                return header(times, pairs, eps) | result
            chart = _bench_proposal(times, pairs, eps)
            if chart:
                from timed_trace import timed_result
                from mixed_replay import mixed_result
                result = timed_result(times, pairs, eps, chart) or mixed_result(
                    times,pairs,eps,chart,exact_fallback=False)
                if result:
                    return header(times, pairs, eps) | result
        elif fit_seconds and (result := find_timed_witness(times, pairs, eps, fit_seconds, bench_only=True)):
            return header(times, pairs, eps) | result
    return None


def practical_result(times, pairs, eps, fit_seconds, *, phase3=True):
    """Fast certificates on normalized data. None passes control to the exact search."""
    common = header(times, pairs, eps)
    support = support_check(times, pairs, eps)
    if support:
        return common | {"status":"NO", "certificate":{"kind":"screen_support", "bound":support}}
    flat = flat_witness(pairs or [(Q(0), Q(0))], eps)
    if flat and (answer := flat_result(pairs, eps, flat["chart"])):
        return common | answer
    conflict = repeated_conflict(times, pairs, eps)
    if conflict:
        graph = graph_on_rows(times, pairs, eps, conflict)
        for proof in no_search_steps(graph):
            if proof is not None:
                return common | no_result(proof, conflict)
    small = sorted((i for i,p in enumerate(pairs) if sum((abs(x)+eps)**2 for x in p) <= 81),
                   key=times.__getitem__)
    for i,j in zip(small, small[1:]):
        proof = close_time_proof(times, pairs, eps, i, j)
        if proof:
            return common | {"status":"NO", "certificate":proof}
    from oscillation import oscillation_no
    from spectral_support import find as spectral_no
    exclusions = (oscillation_no,spectral_no)
    if phase3:
        from endpoint_motion import find as endpoint_no
        from global_action import find as action_no
        exclusions = (endpoint_no,*exclusions,action_no)
    for exclude in exclusions:
        proof = exclude(times,pairs,eps)
        if proof:
            return common | {"status":"NO", "certificate":proof}
    if fit_seconds:
        if checked := find_timed_witness(times,pairs,eps,fit_seconds,phase3=phase3):
            return common | checked
    return None


def any_refinement(times, pairs, epsilon, *, fit_seconds=90, exact_seconds=None, progress=None):
    """Decide any finite rational-time record. Return one scanner or a full-prior NO proof."""
    times, pairs, eps = normalize(times, pairs, epsilon)
    budgets = (fit_seconds,) if exact_seconds is None else (fit_seconds, exact_seconds)
    if any(isinstance(s, bool) or not math.isfinite(s) or s < 0 for s in budgets):
        raise ValueError("accelerator times must be finite and nonnegative")
    if result := practical_result(times,pairs,eps,fit_seconds):
        return result
    common = header(times, pairs, eps)
    graph = build_graph(times, pairs, eps)
    if progress:
        progress("Searching for an exact algebraic scanner or a polynomial contradiction. No time limit.")
    def subgraph_for_rows(rows):
        return graph_on_rows(times, pairs, eps, rows) if len(rows) < len(times) else None
    with ExitStack() as children:
        polls = [children.enter_context(background_worker("native", times, pairs, eps))]
        if exact_seconds is None or exact_seconds > 0:
            polls.append(children.enter_context(background_worker("exact", times, pairs, eps, exact_seconds)))
        status, rows, proof = proof_race(graph, polls, subgraph_for_rows)
    if status == "YES":
        return common | algebraic_result(graph, proof, eps)
    return common | no_result(proof, list(range(len(times))) if rows is None else rows)


# Preserve the original Python entry point and the format of its saved proof receipts.
decide = any_refinement


def verify_result(times, pairs, epsilon, result):
    """Rebuild the receipt and its exact scanner against the caller's own data."""
    try:
        times, pairs, eps = normalize(times, pairs, epsilon)
        common = header(times, pairs, eps)
        proof = result["certificate"]
        kind = proof["kind"]
        answer = None
        if kind == "rational_flat_stack":
            answer = flat_result(pairs, eps, proof["chart"])
        elif kind in ("geometry_affine_separation_v1", "geometry_helly_cover_v1", "lifted_agreement_cover_v1"):
            directory = str(FULL18 / "global_separation_2026_11_18")
            if directory not in sys.path:
                sys.path.insert(0, directory)
            if kind == "lifted_agreement_cover_v1":
                from agreement_cover import verify_lifted_certificate as checker
            else:
                from separation import verify_certificate as checker
            if checker(times, pairs, eps, proof):
                answer = {"status":"NO", "certificate":proof}
        elif kind == "snell_endpoint_motion_v1":
            from endpoint_motion import checked
            i,j = proof["rows"]
            p = checked(times,pairs,eps,i,j)
            if p:
                answer = {"status":"NO","certificate":p}
        elif kind in ("signed_action_probe_v1","phase_origin_fejer_v1"):
            from global_action import replay
            if replay(times,pairs,eps,proof):
                answer = {"status":"NO","certificate":proof}
        elif kind == "mixed_timed_chart_v1":
            from mixed_replay import mixed_result
            answer = mixed_result(times,pairs,eps,proof["chart"],proof["bits"])
        elif kind == "timed_dyadic_chart_v1":
            from timed_trace import timed_result
            answer = timed_result(times,pairs,eps,proof["chart"],proof["bits"])
        elif kind == "modulated_rotor_support_v1":
            from spectral_support import checked
            p = checked(times,pairs,eps,proof["rows"],proof["frequency_grid"],proof["phase_grid"])
            if p:
                answer = {"status":"NO","certificate":p}
        elif kind == "quarter_turn_spectral_support_v1":
            from oscillation import verify_oscillation
            if verify_oscillation(times,pairs,eps,proof):
                answer = {"status":"NO","certificate":proof}
        elif kind == "verified_clock20_chart" and times == CLOCK20:
            answer = clock_result(pairs, eps, proof["chart"])
        elif kind == "short_time_motion":
            i, j = proof["rows"]
            if type(i) is int and type(j) is int:
                p = close_time_proof(times, pairs, eps, i, j)
                if p:
                    answer = {"status":"NO", "certificate":p}
        elif kind == "screen_support":
            bound = support_check(times, pairs, eps)
            if bound:
                answer = {"status":"NO", "certificate":{"kind":kind, "bound":bound}}
        elif kind == "polynomial_contradiction":
            rows = proof["rows"]
            graph = graph_on_rows(times, pairs, eps, rows)
            if verify_no(graph, proof["identity"]):
                answer = no_result(proof["identity"], rows)
        elif kind in ("primitive_element_v1", "algebraic_graph_model_v1"):
            graph = build_graph(times, pairs, eps)
            if kind == "primitive_element_v1":
                valid = verify_yes(graph, proof)
            else:
                from decision_backend import verify_algebraic_model
                valid = verify_algebraic_model(graph, proof)
            if valid:
                answer = algebraic_result(graph, proof, eps)
        # Native floats are for human display. The exact chart and all certified
        # values are bound; libm's last displayed bit can vary across machines.
        if answer is None:
            return False
        expected = common | answer
        display = {"scanner_native_approximate", "max_error_display"}
        return ({k:v for k,v in expected.items() if k not in display}
                == {k:v for k,v in result.items() if k not in display})
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
        return False


def check_chart(times, pairs, eps, chart):
    """Test a supplied scanner; a failed candidate gives no verdict about others."""
    times, pairs, eps = normalize(times, pairs, eps)
    if not isinstance(chart, dict) or set(chart) != set(NATIVE):
        raise ValueError("expected a scanner chart with all eighteen coordinates")
    if all(isinstance(v, (int, str, Q)) for v in chart.values()):
        if result := flat_result(pairs, eps, chart):
            return header(times, pairs, eps) | result
        if times == CLOCK20 and (result := clock_result(pairs, eps, chart)):
            return header(times, pairs, eps) | result
        from timed_trace import timed_result
        if result := timed_result(times,pairs,eps,chart):
            return header(times,pairs,eps) | result
        from mixed_replay import mixed_result
        if result := mixed_result(times,pairs,eps,chart):
            return header(times,pairs,eps) | result
    from decision_backend import certify_chart
    result = certify_chart(times, pairs, eps, chart)
    if result["status"] == "YES":
        graph = build_graph(times, pairs, eps)
        return header(times, pairs, eps) | algebraic_result(graph, result["certificate"], eps)
    return None


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2])
        return
    routing = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    routing.add_argument("--stock-profile",choices=("pair","triple"))
    selected, rest = routing.parse_known_args()
    if selected.stock_profile:
        from stock_search import main as stock_main
        raise SystemExit(stock_main([*rest,"--profile",selected.stock_profile],default_complete=True))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--stock-profile",choices=("pair","triple"),
                        help="require the full-turn PS810 hardware and sampled apertures")
    parser.add_argument("--epsilon", type=Q, help="inclusive error per screen coordinate")
    parser.add_argument("--output", type=Path)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--verify", type=Path, help="replay a saved YES or NO against the input")
    replay.add_argument("--check", type=Path, help="check a scanner chart or replay a saved YES")
    replay.add_argument("--yes-only", action="store_true",
                        help="try a fast benchtop scanner witness and stop after the proposal attempt")
    parser.add_argument("--fit-seconds", type=float,
                        help="proposal time budget (default 5 s for --yes-only, 90 s for a full decision)")
    parser.add_argument("--exact-seconds", type=float, help="cap the parallel NLSAT accelerator, 0 disables it")
    args = parser.parse_args()
    try:
        times, pairs, eps = read_workpiece(args.record, args.epsilon)
        if args.verify:
            saved = json.loads(args.verify.read_text(encoding="utf-8-sig"))
            valid = verify_result(times, pairs, eps, saved)
            answer = {"verified":valid, "status":saved["status"]} if valid else {"verified":False}
        elif args.check:
            saved = json.loads(args.check.read_text(encoding="utf-8-sig"))
            if "certificate" in saved:
                checked = saved if saved.get("status") == "YES" and verify_result(times, pairs, eps, saved) else None
            else:
                checked = check_chart(times, pairs, eps, saved.get("chart", saved))
            valid = checked is not None
            answer = checked if valid else {"verified":False}
        elif args.yes_only:
            result = quick_yes(times, pairs, eps, fit_seconds=5 if args.fit_seconds is None else args.fit_seconds)
            valid = result is not None
            answer = result if valid else header(times, pairs, eps) | {"status": "NO_WITNESS_FOUND"}
        else:
            valid = True
            answer = any_refinement(times, pairs, eps, fit_seconds=90 if args.fit_seconds is None else args.fit_seconds,
                                    exact_seconds=args.exact_seconds,
                                    progress=lambda message: print(message, file=sys.stderr, flush=True))
        encoded = json.dumps(answer, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(encoded+"\n", encoding="utf-8")
        print(encoded)
        if not valid:
            raise SystemExit(1)
    except (ImportError, KeyError, OSError, TypeError, ValueError, ZeroDivisionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
