"""Find and replay a scanner for a finite rational timed workpiece on a named stock profile."""

import argparse
from fractions import Fraction as Q
from importlib import import_module
from itertools import combinations, product
import json
from pathlib import Path

if __package__:
    from . import stock
else:
    import stock
import geometry_witness as geometry
import range_bound as bounds


def cover_plans(profile, time_extent, slack):
    """All stage placements and orientation charts, including true hardware endpoints."""
    count, cap = stock.PROFILES[profile]
    slack = stock.graph.exact(slack)
    if slack <= 0:
        raise ValueError("a cover requires a positive screen margin in mm")
    for active in combinations((1,2,3), count):
        for signs in product((1,-1), repeat=count):
            bits = 96
            while True:
                domain = bounds.stock_domain(active, signs, cap, bits)
                try:
                    counts, size, error = bounds.stock_cover(domain,time_extent,slack,profile_geometry=True)
                    break
                except ValueError as exc:
                    if "endpoint precision" not in str(exc):
                        raise
                    bits *= 2
            yield domain, counts, size, error


def fit_at(times, pairs, eps, profile, center, *, numeric=True, pins=0, exact_equalities=False,
           polish_optics=False):
    """Profile geometry and optionally polish optics. Every result passes stock replay."""
    test = lambda chart: stock.stock_result(times,pairs,eps,chart,profile,exact_contact=False)
    if result := test(center):
        return result
    if 0 < pins <= 4:
        from implicit_geometry import try_implicit
        result = try_implicit(times,pairs,eps,profile,center)
        if result:
            return result
    if numeric:
        try:
            chart = geometry.propose_geometry(times,pairs,eps,center,aperture_radius=stock.RADIUS)
        except (ImportError, ArithmeticError, ValueError, RuntimeError):
            chart = None
        if chart and (result := test(chart)):
            return result
        if polish_optics and not pins:
            try:
                from closed_band import propose
                adjusted = propose(times,pairs,eps,profile,(center,chart))
            except (ImportError, ArithmeticError, ValueError, RuntimeError):
                adjusted = None
            if adjusted and (result := test(adjusted)):
                return result
    if pins and exact_equalities:
        chart = geometry.hybrid_geometry(times,pairs,eps,center,aperture_radius=stock.RADIUS)
        if chart:
            return stock.stock_result(times,pairs,eps,chart,profile)
    return None


def margin_geometry(times, pairs, eps, center, screen_margin, face_margin):
    """Finite rational separation at fixed stock optics for a positive-margin promise.

    Every returned geometry has replay margin. A miss excludes geometries with
    both of the specified clearances. Uniform stock travel bounds apply to the
    entire geometry box, so the LP need only include screen and aperture rows.
    """
    optic, box, bands = geometry._input(times,pairs,eps,center,None)
    R = stock.RADIUS
    if not 0 < screen_margin <= eps or not 0 < face_margin <= R:
        raise ValueError("invalid fixed-geometry margin")
    bits = 64
    while True:
        cells = 1 << (bits//4)
        enough = 2*R/cells <= face_margin/4
        rows, surfaces = [], []
        try:
            for observed,(x,y,_,faces) in geometry._enclosed_forms(optic,bands,bits):
                enough &= all(geometry._center_error(f,box)[1] <= screen_margin/4 for f in (x,y))
                rows.extend(geometry._screen_rows(x,y,observed,box,-1,reserve=screen_margin/4))
                for face in faces:
                    estimates = [geometry._center_error(f,box) for f in face]
                    error = sum(e for _,e in estimates)
                    enough &= error <= face_margin/4
                    surfaces.append(([mid for mid,_ in estimates],R-face_margin/4-error))
        except (geometry._InvalidDirections, ArithmeticError):
            enough = False
        if enough:
            point = geometry._linear_geometry(rows,box,rational=True,faces=surfaces,cells=cells)
            return None if point is None else geometry._pack(optic,point)
        bits *= 2


def fast_yes(times, pairs, eps, profile, *, exact_equalities=False, diagnostics=None):
    times, pairs, eps = stock.public.normalize(times,pairs,eps)
    stock.header(times,pairs,eps,profile)
    active = (1,2) if profile == "pair" else (1,2,3)
    nominal = bounds.stock_domain(active).chart_at()
    if not times:
        return stock.stock_result(times,pairs,eps,nominal,profile)
    origin = min(times)
    local = tuple(t-origin for t in times)
    _,_,bands = geometry._input(local,pairs,eps,nominal,None)
    if any(lx>hx or ly>hy for lx,hx,ly,hy in bands.values()):
        if diagnostics is not None:
            diagnostics["disjoint_bands_at_one_time"] = True
        return None
    pins = sum(int(lx==hx)+int(ly==hy) for lx,hx,ly,hy in bands.values())
    if len(bands) == 1 and pins:
        result = fit_at(local,pairs,eps,profile,nominal,pins=pins)
        if result:
            return stock.at_origin(times,pairs,eps,profile,origin,result)
    paired_bands = {t:((lx,hx),(ly,hy)) for t,(lx,hx,ly,hy) in bands.items()}
    narrow = any(0 < (hi-lo)*2**44 <= max(1,abs(lo),abs(hi))
                 for row in paired_bands.values() for lo,hi in row)
    methods = [("phase","phase_lift","proposed_charts"),
               ("interlaced","coset_recovery","proposed_interlaced"),
               ("torus","torus_recovery","proposed_torus"),
               ("offset","phase_lift","proposed_wide")]
    for label,module,entry in methods:
        try:
            propose = getattr(import_module(module),entry)
            for chart in propose(local,pairs,eps,profile,diagnostics=diagnostics):
                if diagnostics is not None:
                    key = label+"_charts_tried"
                    diagnostics[key] = 1 + diagnostics.get(key,0)
                result = fit_at(local,pairs,eps,profile,chart,pins=pins,exact_equalities=exact_equalities,
                                polish_optics=True)
                if not result and narrow:
                    from narrow_refine import refined_charts
                    slots = [j for j in range(3) if chart[f"r{j+1}"]]
                    corrected = refined_charts(chart,sorted(bands),paired_bands,slots,
                                               [[j] for j in slots],stock.PROFILES[profile][1])
                    for refined in corrected:
                        result = fit_at(local,pairs,eps,profile,refined,pins=pins,
                                        exact_equalities=exact_equalities,polish_optics=True)
                        if result:
                            break
                if result:
                    return stock.at_origin(times,pairs,eps,profile,origin,result)
        except (ImportError, ArithmeticError, ValueError, RuntimeError) as exc:
            if diagnostics is not None:
                diagnostics[label+"_search_stopped"] = type(exc).__name__
    try:
        from full_phase_proposals import proposed_optics
        for index,chart in enumerate(proposed_optics(local,pairs,eps,profile,diagnostics=diagnostics)):
            if diagnostics is not None:
                diagnostics["charts_tried"] = 1 + diagnostics.get("charts_tried",0)
            result = fit_at(local,pairs,eps,profile,chart,pins=pins,exact_equalities=exact_equalities,
                            polish_optics=True)
            if result:
                return stock.at_origin(times,pairs,eps,profile,origin,result)
            if index == 0:
                # Use the optical residual of one failed physical chart to
                # estimate its missing integer turns jointly across stages.
                try:
                    from alias_correction import repaired_charts
                    for repaired in repaired_charts(local,pairs,eps,profile,chart,diagnostics=diagnostics):
                        if diagnostics is not None:
                            diagnostics["turn_charts_tried"] = 1 + diagnostics.get("turn_charts_tried",0)
                        result = fit_at(local,pairs,eps,profile,repaired,pins=pins,exact_equalities=exact_equalities,
                                        polish_optics=True)
                        if result:
                            return stock.at_origin(times,pairs,eps,profile,origin,result)
                except (ImportError, ArithmeticError, ValueError, RuntimeError) as exc:
                    if diagnostics is not None:
                        diagnostics["turn_correction_stopped"] = type(exc).__name__
    except (ImportError, ArithmeticError, ValueError, RuntimeError) as exc:
        if diagnostics is not None:
            diagnostics["numerical_proposal_stopped"] = type(exc).__name__
    return None


def _branch(times, pairs, eps, profile, domain, counts, time_extent, slack):
    """Visit optical cell blocks. Each advance processes at most one node."""
    weights = {k: bounds.forward_modulus(time_extent,{k:1},domain.active,linear=True).screen
               for k in counts}
    transfer = bounds.interiorize(slack,domain.active)
    stack = [{k:(0,n-1) for k,n in counts.items()}]
    while stack:
        block = stack.pop()
        middle = {k:(lo+hi)//2 for k,(lo,hi) in block.items()}
        center = domain.chart_at(middle,counts)
        # A subtree need only preserve its grid representatives. The cover theorem
        # independently transfers an original strictly feasible scanner to one of them.
        radius = {k:max(center[k]-domain.axes[k].midpoint(lo,counts[k]),
                        domain.axes[k].midpoint(hi,counts[k])-center[k])
                  for k,(lo,hi) in block.items()}
        error = bounds.forward_modulus(time_extent,radius,domain.active).screen
        result = None
        if geometry.outer_geometry_possible(times,pairs,eps+error,center):
            result = fit_at(times,pairs,eps,profile,center)
            splits = [k for k,(lo,hi) in block.items() if lo < hi]
            if not result and not splits:
                chart = margin_geometry(times,pairs,eps,center,transfer.measurement_slack/2,
                                        transfer.aperture_slack/2)
                if chart:
                    bits = 64
                    while result is None:
                        result = stock.stock_result(times,pairs,eps,chart,profile,bits=bits,exact_contact=False)
                        bits *= 2
            elif not result:
                k = max(splits,key=lambda j:weights[j]*radius[j])
                lo, hi = block[k]
                mid = middle[k]
                stack.extend((block | {k:(mid+1,hi)}, block | {k:(lo,mid)}))
        yield result
        if result:
            return


def cover_search(times, pairs, eps, profile, slack, *, max_nodes=None):
    """Finite positive-margin search. A budget or exhausted promise gives no infeasibility verdict."""
    times, pairs, eps = stock.public.normalize(times,pairs,eps)
    slack = stock.graph.exact(slack)
    if not 0 < slack <= eps:
        raise ValueError("expected a promised positive screen margin no larger than epsilon")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 0):
        raise ValueError("node budget must be a nonnegative integer")
    origin = (min(times)+max(times))/2 if times else Q(0)
    local = tuple(t-origin for t in times)
    T = max(map(abs,local),default=Q(0))
    branches = [_branch(local,pairs,eps,profile,d,n,T,slack) for d,n,_,_ in cover_plans(profile,T,slack)]
    visits = 0
    while branches and (max_nodes is None or visits < max_nodes):
        for branch in branches[:]:
            if visits == max_nodes:
                break
            try:
                result = next(branch)
            except StopIteration:
                branches.remove(branch)
                continue
            visits += 1
            if result:
                return stock.at_origin(times,pairs,eps,profile,origin,result), visits
    return None, visits


def main(argv=None, *, default_complete=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workpiece",type=Path)
    parser.add_argument("--profile", choices=stock.PROFILES, required=True)
    parser.add_argument("--epsilon",type=Q)
    parser.add_argument("--output",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--yes-only",action="store_true",help="stop after the fast witness search")
    mode.add_argument("--verify",type=Path)
    mode.add_argument("--check",type=Path,help="check a supplied native scanner chart")
    mode.add_argument("--cover",type=Q,metavar="MARGIN_MM",help="search a finite cover after fast proposals")
    mode.add_argument("--bound",type=Q,metavar="MARGIN_MM",help="compute the cover size without running it")
    mode.add_argument("--complete",action="store_true",help="follow a fast miss with exact YES/NO proof search")
    parser.add_argument("--max-nodes",type=int,help="optional node budget for --cover")
    parser.add_argument("--clock-cover",action="store_true",
                        help="use the minimum of a direct and a cadence-lifted speed net with --cover or --bound")
    parser.add_argument("--period",type=Q,metavar="SECONDS",
                        help="positive rational cadence for --clock-cover (default: average distinct sample gap)")
    parser.add_argument("--exact-equalities", action="store_true",
                        help="allow costly algebraic geometry fits on pinned coordinates during proposal search")
    args = parser.parse_args(argv)
    times, pairs, eps = stock.public.read_workpiece(args.workpiece,args.epsilon,extra_models=(stock.MODEL,))
    profile = args.profile
    if args.max_nodes is not None and (args.cover is None or args.max_nodes < 0):
        parser.error("--max-nodes requires --cover and a nonnegative integer")
    if args.cover is not None and not 0 < args.cover <= eps:
        parser.error("--cover requires a positive margin no larger than epsilon")
    if args.clock_cover and args.cover is None and args.bound is None:
        parser.error("--clock-cover requires --cover or --bound")
    if args.period is not None and (not args.clock_cover or args.period <= 0):
        parser.error("--period requires --clock-cover and a positive cadence in seconds")
    if args.clock_cover:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"clock_recovery_2026_11_19"))
        import clock_theory
    valid = True
    if args.verify:
        saved = json.loads(args.verify.read_text(encoding="utf-8-sig"))
        valid = stock.verify(times,pairs,eps,profile,saved)
        answer = {"verified":valid}
    elif args.check:
        supplied = json.loads(args.check.read_text(encoding="utf-8-sig"))
        if "certificate" in supplied:
            answer = supplied if supplied.get("status") == "YES" and stock.verify(times,pairs,eps,profile,supplied) else None
        else:
            origin = Q(supplied.get("phase_origin_s","0"))
            local = tuple(t-origin for t in times)
            answer = stock.stock_result(local,pairs,eps,supplied.get("chart_exact",supplied),profile)
            answer = stock.at_origin(times,pairs,eps,profile,origin,answer)
        valid = bool(answer)
        answer = answer or {"verified":False}
    elif args.bound is not None:
        if not 0 < args.bound <= eps:
            parser.error("--bound requires a positive margin no larger than epsilon")
        if args.clock_cover:
            answer = clock_theory.cover_report(times,profile,args.bound,args.period)
        else:
            T = (max(times)-min(times))/2 if times else Q(0)
            counts = [size for _,_,size,_ in cover_plans(profile,T,args.bound)]
            answer = {"profile":profile,"half_time_span_s":str(T),"margin_mm":str(args.bound),
                      "signed_placements":len(counts),"grid_points_before_pruning":str(sum(counts))}
    else:
        need_decision = args.complete or (default_complete and not args.yes_only and args.cover is None)
        conflict = need_decision and stock.public.repeated_conflict(times,pairs,eps)
        diagnostics = {}
        answer = None if conflict else fast_yes(times,pairs,eps,profile,exact_equalities=args.exact_equalities,
                                                 diagnostics=diagnostics)
        if not answer and need_decision:
            answer = stock.complete_decision(times,pairs,eps,profile)
        elif not answer and args.cover is not None:
            if args.clock_cover:
                answer, visits = clock_theory.cover_witness(times,pairs,eps,profile,args.cover,
                                                            period=args.period,max_nodes=args.max_nodes)
            else:
                answer, visits = cover_search(times,pairs,eps,profile,args.cover,max_nodes=args.max_nodes)
            diagnostics["cover_nodes_visited"] = visits
        valid = bool(answer)
        answer = answer or stock.header(times,pairs,eps,profile) | {"status":"NO_WITNESS_FOUND","search":diagnostics}
    encoded = json.dumps(answer,indent=2,allow_nan=False)
    if args.output:
        args.output.write_text(encoded+"\n",encoding="utf-8")
    print(encoded)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
