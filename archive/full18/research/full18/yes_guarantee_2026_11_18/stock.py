"""Full-turn PS810 witness receipts with closed bands and sampled clear apertures."""

from dataclasses import replace
from fractions import Fraction as Q
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "total_decision_2026_11_18"),
                str(HERE.parent / "practical_2026_11_18")]
import decide_workpiece as public
import decision_backend as algebra
import optical_graph as graph
import range_bound as bounds
import timed_trace

MODEL = "coupled_snell_full_turn_ps810_stock_v1"
RADIUS = bounds.APERTURE_RADIUS
PROFILES = {"pair": (2, bounds.SLOW_CAP), "triple": (3, bounds.FAST_CAP)}


def header(times, pairs, eps, profile):
    if profile not in PROFILES:
        raise ValueError("choose the pair or triple motor profile")
    return public.header(times, pairs, eps) | {"model": MODEL, "profile": profile}


def _admits_rational_optics(chart, profile):
    active = tuple(j for j in (1, 2, 3) if chart[f"r{j}"])
    count, cap = PROFILES[profile]
    if len(active) != count:
        return False
    signs = tuple(1 if chart[f"r{j}"] > 0 else -1 for j in active)
    bits = 64
    while True:
        axes = bounds.stock_domain(active, signs, cap, bits).axes
        opt = [(a, chart[k]) for k, a in axes.items() if k not in bounds.GEOMETRY]
        if any(v < a.outer_lo or v > a.outer_hi for a, v in opt):
            return False
        if all(a.inner_lo <= v <= a.inner_hi for a, v in opt):
            return True
        # The nonrational endpoints are tangents of rational multiples of pi,
        # strictly between 0 and 1 in magnitude. No rational candidate equals one.
        bits *= 2


def _cap(b, name, turns):
    """Isolate tan(2*pi*turns) by a rational bracket and binary unit-circle powering."""
    lo, hi = bounds._tan_turns(turns, 96)
    order = (2*turns).denominator
    if not 0 < lo < hi < 1 or order * (hi-lo) >= 1:
        raise ArithmeticError("stock tangent root is not isolated")
    v = b.var(name)
    b.interval(v, lo, hi, name)
    z = b.cayley(name+"_cayley", v)
    power = (graph.Expr.of(1), graph.Expr.of(0))
    for bit, digit in enumerate(bin(order)[2:]):
        power = b.multiply(f"{name}_square_{bit}", power, power)
        if digit == "1":
            power = b.multiply(f"{name}_times_{bit}", power, z)
    b.atom("eq", power[0]-1, name+"_unity_re")
    b.atom("eq", power[1], name+"_unity_im")
    return v


def stock_graph(times, pairs, eps, profile):
    """Every chart and every closed endpoint of the named stock family."""
    count, speed = PROFILES[profile]
    def prior(b, x):
        low = _cap(b, "stock_low", (bounds.WEDGE_DEGREES-bounds.WEDGE_TOLERANCE)/360)
        high = _cap(b, "stock_high", (bounds.WEDGE_DEGREES+bounds.WEDGE_TOLERANCE)/360)
        cap = _cap(b, "stock_motor", speed/40)
        beam = _cap(b, "stock_launch", Q(25, 360))
        moving = []
        for j in (1, 2, 3):
            m = b.var(f"stock_active_{j}")
            moving.append(m)
            b.atom("eq", m*(m-1), f"stock_flag_{j}")
            r, v, p = (x[f"{prefix}{j}"] for prefix in "rvp")
            b.atom("eq", x[f"n{j}"]-bounds.INDEX, f"stock_glass_{j}")
            b.atom("ge", r*r-m*low*low, f"stock_min_wedge_{j}")
            b.atom("ge", m*high*high-r*r, f"stock_max_wedge_{j}")
            b.atom("ge", m*cap*cap-v*v, f"stock_speed_{j}")
            b.atom("ge", m-p*p, f"stock_phase_{j}")
        b.atom("eq", sum(moving)-count, "stock_active_count")
        for n in ("tx", "ty"):
            b.atom("ge", beam*beam-x[n]*x[n], "stock_launch_"+n)
    result = graph.build_graph(times, pairs, eps, angular_prior=prior)
    def var(name):
        return graph.Expr({((name, 1),): Q(1)})
    extra, labels = [], []
    for i, t in enumerate(times):
        if result.outputs[i][0] != f"k{i}_j3_next_x":
            continue  # shared duplicate-time ray
        x, y = var("bx")+6*var("tx"), var("by")+6*var("ty")
        for j in (1, 2, 3):
            tag = f"k{i}_j{j}"
            extra.append(("ge", dict(RADIUS**2-x*x-y*y)))
            labels.append(tag+"_entry_aperture")
            x, y = var(tag+"_exit_x"), var(tag+"_exit_y")
            height = var(tag+"_ux")*x + var(tag+"_uy")*y
            extra.append(("ge", dict(RADIUS**2-x*x-y*y-height*height)))
            labels.append(tag+"_exit_aperture")
            x, y = var(tag+"_next_x"), var(tag+"_next_y")
    return replace(result, atoms=(*result.atoms, *extra), labels=(*result.labels, *labels))


def _exact_row(t, pair, eps, encoded):
    """Independent algebraic replay of one ambiguous time; all operations stay exact."""
    from mixed_replay import ray_values
    values = ray_values(t, [pair], eps, encoded)
    if values is None:
        return False
    x, y = (values["b"+a]+6*values["t"+a] for a in "xy")
    for j in (1, 2, 3):
        tag = f"k0_j{j}"
        if x*x+y*y > RADIUS**2:
            return False
        x, y = (values[tag+"_exit_"+a] for a in "xy")
        height = values[tag+"_ux"]*x+values[tag+"_uy"]*y
        if x*x+y*y+height*height > RADIUS**2:
            return False
        x, y = (values[tag+"_next_"+a] for a in "xy")
    return True


def _bracket(value, bits):
    radius = Q(1, 2**bits)
    digits = max(8, bits//3)
    while True:
        middle = value.approx(digits).as_fraction()
        lo, hi = middle-radius, middle+radius
        if value >= lo and value <= hi:
            return lo, hi
        digits *= 2


def _uncertain_rows(times,pairs,eps,native,rows,bits):
    """Return unresolved indices, or None when any row rigorously rejects this point."""
    from mixed_replay import coordinate_bounds
    intervals = {k: _bracket(native[k],bits) for k in bounds.GEOMETRY if not isinstance(native[k],Q)}
    faces = []
    trace = timed_trace.trace_rays([times[i] for i in rows],native,bits,faces=faces,geometry_intervals=intervals)
    if trace is None:
        return list(rows)
    ambiguous = []
    for j,(i,hit) in enumerate(zip(rows,trace[0],strict=True)):
        radii = faces[6*j:6*j+6]
        if len(radii) != 6:
            raise ArithmeticError("missing face check")
        coords = coordinate_bounds(native,times[i],hit)
        if (any(r.lower > RADIUS**2 for r in radii) or
                any(lo > y+eps or hi < y-eps for (lo,hi),y in zip(coords,pairs[i]))):
            return None
        if (any(r.upper > RADIUS**2 for r in radii) or
                any(lo < y-eps or hi > y+eps for (lo,hi),y in zip(coords,pairs[i]))):
            ambiguous.append(i)
    return ambiguous


def stock_result(times, pairs, eps, chart, profile, *, bits=80, exact_contact=True):
    """Return an independently replayable YES on this profile; a miss gives None.

    The point route admits rational optics and rational or encoded real-algebraic
    geometry. The full-graph receipt also permits algebraic optical settings.
    """
    times, pairs, eps = public.normalize(times, pairs, eps)
    common = header(times, pairs, eps, profile)
    if type(bits) is not int or bits < 32:
        raise ValueError("expected at least 32 dyadic precision bits")
    if set(chart) != set(graph.NATIVE):
        raise ValueError("expected the entire stock scanner chart")
    native = {k: (algebra._decode(v) if k in bounds.GEOMETRY and isinstance(v, dict) else graph.exact(v))
              for k, v in chart.items()}
    if not _admits_rational_optics(native, profile):
        return None
    for k, lo, hi in (("bx",-5,5),("by",-5,5),("d",50,200),("g",2,15)):
        if native[k] < lo or native[k] > hi:
            return None
    encoded = {k: algebra._serialize(v) for k, v in native.items()}
    ambiguous = _uncertain_rows(times,pairs,eps,native,range(len(times)),bits)
    if ambiguous:
        scalars = [eps, *(q for i in ambiguous for q in (times[i],*pairs[i]))]
        height = max(max(abs(q.numerator).bit_length(),q.denominator.bit_length()) for q in scalars)
        ambiguous = _uncertain_rows(times,pairs,eps,native,ambiguous,max(2*bits,bits+2*height))
    if ambiguous is None:
        return None
    if ambiguous and (not exact_contact or
                      not all(_exact_row(times[i], pairs[i], eps, encoded) for i in ambiguous)):
        return None
    return common | {"status": "YES", "chart_exact": encoded,
                     "certificate": {"kind": "stock_point_v1", "bits": bits, "exact_rows": ambiguous},
                     "max_component_error_upper": str(eps)}


def complete_decision(times, pairs, eps, profile):
    """Race full-graph algebraic witnesses and rational refutations on the same domain."""
    times, pairs, eps = public.normalize(times, pairs, eps)
    if rows := public.repeated_conflict(times,pairs,eps):
        return header(times,pairs,eps,profile) | {"status":"NO","certificate":{"kind":"stock_disjoint_rows_v1","rows":rows}}
    origin = min(times,default=Q(0))
    local = tuple(t-origin for t in times)
    g = stock_graph(local, pairs, eps, profile)
    status, _, proof = public.proof_race(g)
    if status == "YES":
        result = public.algebraic_result(g, proof, eps)
    else:
        result = public.no_result(proof, None)
    return at_origin(times,pairs,eps,profile,origin,header(local,pairs,eps,profile) | result)


def at_origin(times, pairs, eps, profile, origin, result):
    """The returned controller phase is specified at the indicated exact epoch."""
    if not origin or not result:
        return result
    return result | header(times,pairs,eps,profile) | {"phase_origin_s":str(origin)}


def verify(times, pairs, eps, profile, result):
    try:
        times, pairs, eps = public.normalize(times, pairs, eps)
        if "phase_origin_s" in result:
            origin = graph.exact(result["phase_origin_s"])
            if not origin or str(origin) != result["phase_origin_s"]:
                return False
            local = tuple(t-origin for t in times)
            inner = {k:v for k,v in result.items() if k != "phase_origin_s"} | header(local,pairs,eps,profile)
            return at_origin(times,pairs,eps,profile,origin,inner) == result and verify(local,pairs,eps,profile,inner)
        proof = result["certificate"]
        if proof["kind"] == "stock_implicit_geometry_v1":
            from implicit_geometry import replay
            return replay(times,pairs,eps,profile,result)
        if proof["kind"] == "stock_disjoint_rows_v1":
            rows = public.repeated_conflict(times,pairs,eps)
            return bool(rows) and result == header(times,pairs,eps,profile) | {
                "status":"NO","certificate":{"kind":"stock_disjoint_rows_v1","rows":rows}}
        if proof["kind"] == "polynomial_contradiction" and proof["rows"] is None:
            g = stock_graph(times,pairs,eps,profile)
            return (public.verify_no(g, proof["identity"]) and
                    result == header(times,pairs,eps,profile) | public.no_result(proof["identity"], None))
        if proof["kind"] == "stock_point_v1":
            expected = stock_result(times,pairs,eps,result["chart_exact"],profile,bits=proof["bits"])
            return expected is not None and expected == result
        if proof["kind"] == "primitive_element_v1":
            from algebraic_witness import verify_yes
            g = stock_graph(times,pairs,eps,profile)
            if verify_yes(g, proof):
                expected = header(times,pairs,eps,profile) | public.algebraic_result(g,proof,eps)
                return {k:v for k,v in expected.items() if k!="scanner_native_approximate"} == {
                    k:v for k,v in result.items() if k!="scanner_native_approximate"}
        return False
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError):
        return False
