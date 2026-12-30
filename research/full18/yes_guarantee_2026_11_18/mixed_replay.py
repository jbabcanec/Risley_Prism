"""Replay a rational native chart on the original closed full18 prior and bands."""

from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
import sys

FULL18 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FULL18 / "practical_2026_11_18"), str(FULL18 / "total_decision_2026_11_18")]
import decide_workpiece as public
import decision_backend as algebra
import optical_graph as graph
import timed_trace

KIND = "mixed_timed_chart_v1"


def _original_prior(chart):
    caps = graph.cap_descriptors()
    return (all(Q(13, 10) <= chart[f"n{j}"] <= Q(9, 5) for j in (1, 2, 3))
            and 2 <= chart["g"] <= 15 and 50 <= chart["d"] <= 200
            and all(abs(chart["b"+a]) <= 5 for a in "xy")
            and all(public.within_cap(chart[key], caps[name])
                    for name, group in graph.CAP_GROUPS.items() for key in group))


def coordinate_bounds(chart, t, hit):
    """Tighten a physical hit when the incident ray and all normals lie in a coordinate plane.

    Snell preserves zero momentum in the perpendicular component. Every
    flight then leaves its source coordinate exactly unchanged. Use only on
    rows for which forward traversal was independently proved.
    """
    answer = []
    for axis, value in zip("xy", hit, strict=True):
        fixed = chart["t"+axis] == 0
        for j in (1, 2, 3):
            if not fixed or chart[f"r{j}"] == 0:
                continue
            p = chart[f"p{j}"]
            fixed = ((t == 0 or chart[f"v{j}"] == 0)
                     and (p*p == 1 if axis == "x" else p == 0))
        if fixed:
            source = chart["b"+axis]
            answer.append((source, source))
        else:
            answer.append((value.lower, value.upper))
    return tuple(answer)


def ray_values(t, pairs, eps, encoded):
    """Exact physical lift at one clock time after the caller has checked its chart prior.

    Parallel plates make both rotor coordinates physically irrelevant at
    that slot. Removing these rotations avoids extracting a root with an
    arbitrarily large clock denominator for an inactive plate.
    """
    chart = dict(encoded)
    for j in (1, 2, 3):
        if isinstance(chart[f"r{j}"], str) and Q(chart[f"r{j}"]) == 0:
            chart[f"v{j}"] = chart[f"p{j}"] = "0"
    times = [t] * len(pairs)
    ray = graph.build_graph(times, pairs, eps, angular_prior=lambda b, x: None)
    try:
        return algebra._lift(ray, times, pairs, eps, chart)
    except algebra._RejectedPoint:
        return None


def _classify(hit, observations, eps):
    maximum = Q(0)
    for (low, high), (smallest, largest) in zip(hit, observations, strict=True):
        if high < largest-eps or low > smallest+eps:
            return "outside", None
        maximum = max(maximum, largest-low, high-smallest)
    return ("inside" if maximum <= eps else "uncertain"), maximum


def _retry_precision(t, observations, eps, bits):
    # Interior distances may have much finer resolution than the initial
    # dyadic grid. Try a data-sized precision before exact root isolation.
    scalars = [t, eps, *(v for component in observations for v in component)]
    height = max(max(abs(v.numerator).bit_length(), v.denominator.bit_length()) for v in scalars)
    return max(2*bits, bits+2*height)


def mixed_result(times, pairs, epsilon, chart, bits=80, *, exact_fallback=True):
    """Return the inner public YES result or None for this supplied rational scanner.

    The observations and chart are independently parsed on every replay.
    At one time, all rows constrain the same ray. Only the two coordinate
    extrema of their centers affect the required error. Exact algebraic work
    uses the individual rational clock at each remaining ambiguous time.
    Disabling this last stage permits opportunistic use in a bounded search.
    """
    times, pairs, eps = public.normalize(times, pairs, epsilon)
    if type(bits) is not int or bits < 32:
        raise ValueError("dyadic ray precision must be at least 32 bits")
    if not isinstance(chart, dict) or set(chart) != set(graph.NATIVE):
        raise ValueError("expected all eighteen native chart coordinates")
    native = {k: graph.exact(v) for k, v in chart.items()}
    if not _original_prior(native):
        return None
    encoded = {k: str(v) for k, v in native.items()}
    groups = defaultdict(list)
    for i, t in enumerate(times):
        groups[t].append(i)
    bounds = {}
    for t, rows in groups.items():
        bounds[t] = tuple((min(pairs[i][a] for i in rows), max(pairs[i][a] for i in rows))
                          for a in (0, 1))
        if any(hi-lo > 2*eps for lo, hi in bounds[t]):
            return None
    all_times = tuple(groups)
    batch = timed_trace.trace_rays(all_times, native, bits)
    maximum = Q(0)
    refined, algebraic = [], []
    for j, (t, rows) in enumerate(groups.items()):
        state, error = "uncertain", None
        if batch is None:
            # An uncertain traversal in one row must not force a high-degree
            # lift for every other row on a distinct clock.
            local = timed_trace.trace_rays([t], native, bits)
            hit = local[0][0] if local is not None else None
        else:
            hit = batch[0][j]
        if hit is not None:
            state, error = _classify(coordinate_bounds(native,t,hit), bounds[t], eps)
        if state == "uncertain":
            precision = _retry_precision(t, bounds[t], eps, bits)
            local = timed_trace.trace_rays([t], native, precision)
            if local is not None:
                state, error = _classify(coordinate_bounds(native,t,local[0][0]), bounds[t], eps)
                if state == "inside":
                    refined.append([rows[0], precision])
        if state == "outside":
            return None
        if state == "uncertain":
            if not exact_fallback:
                return None
            # These two exact rows impose the same intersection of coordinate
            # bands as every original row at this time.
            low, high = zip(*bounds[t])
            if ray_values(t, [low, high] if low != high else [low], eps, encoded) is None:
                return None
            error = eps
            algebraic.append(rows[0])
        maximum = max(maximum, error)
    return {"status": "YES", "chart": encoded,
            "scanner_native_approximate": timed_trace.native_display(native),
            "max_component_error_upper": str(maximum), "certified_slack": str(eps-maximum),
            "certificate": {"kind": KIND, "chart": encoded, "bits": bits,
                            "refined_rows": refined, "algebraic_rows": algebraic}}
