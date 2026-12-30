"""Single dispatch and proof boundary for all exposure modes."""
from math import inf, isfinite
from time import perf_counter

from . import cover
from .exclude import exclusion
from .guaranteed import guaranteed
from .problem import Problem, number, encode
from .proof import FIELDS, flat, witness


def _exclude(p):
    slots = p.slots
    if p.mode == "grid" and len(p.points)>1 and p.deadline==0:
        slots = None
    return exclusion(p.points,p.epsilon,p.deadline,p.ordered,
                     slots if p.ordered else None,p.prior)


def _relax(p,margin):
    if not margin:
        return p
    return Problem(p.points,p.epsilon+margin,times=p.times,ordered=p.ordered,
                   deadline=p.deadline,mode=p.mode,prior=p.prior,ticks=p.ticks)


def _precision(p):
    e = p.epsilon
    return max(80,e.denominator.bit_length()-e.numerator.bit_length()+52)


def _discovery(p,stop,split=False):
    import numpy as np
    y = np.asarray(p.points,float)
    e = float(p.epsilon)
    if not np.isfinite(y).all() or not isfinite(e):
        return
    with np.errstate(all="ignore"):
        if split:
            from . import projected
            # Reserve time for the original optimizer on rank-deficient
            # records and poor local projections.
            now = perf_counter()
            try:
                yield from projected.proposals(p,now+.55*max(0.,stop-now))
            except (np.linalg.LinAlgError,ValueError,ArithmeticError,RuntimeError):
                pass
        if p.mode=="free" and p.prior=="december":
            from . import fast_disk
            for x,t in fast_disk.proposals(y,e,p.deadline,p.ordered,stop):
                yield "disk",x,t
        from . import propose, wide
        try:
            if p.mode=="free":
                for x,t in wide.proposals(p,y,e,stop):
                    yield "three_wedges",x,t
                for x,t in propose.independent(p,y,e,stop):
                    yield "three_angles",x,t
            for x,t in propose.fitted(p,y,e,stop):
                yield "joint_fit",x,t
        except np.linalg.LinAlgError as exc:
            raise ArithmeticError("numerical step failed") from exc


def solve(p, *, seconds=5., boxes=2048, margin=0, numeric=True, construct=False,
          uncapped=False, compress=False, classic=False):
    """Return a JSON-ready receipt. Time limits are cooperative between operations.

    'construct' also enables the uncapped rational disk fallback, if applicable.
    A nonzero margin explicitly permits a separate RELAXED verdict. It never
    changes what YES or NO means. 'classic' enables the original 18-variable
    bounded search for comparisons. No random search or instance database.
    """
    if not isinstance(p,Problem):
        raise TypeError("expected a Problem")
    if not isfinite(seconds) or seconds<0 or type(boxes) is not int or boxes<0:
        raise ValueError("expected nonnegative seconds and integer box limit")
    margin = number(margin)
    if margin<0:
        raise ValueError("expected nonnegative margin")
    assigned = p.mode in ("grid","timed") and p.ordered
    split = assigned and p.prior=="december" and not classic
    if uncapped and not (margin or split or (assigned and p.prior=="october")):
        raise ValueError("uncapped needs a positive margin or an assigned clock with exact backend")
    if compress and (p.prior!="december" or not p.ordered or p.mode not in ("grid","timed")):
        raise ValueError("compression needs an assigned December clock")
    start = perf_counter()
    stop = start+seconds
    target = _relax(p,margin)
    stats = {"candidates":0,"replay_s":0.}
    stamp = p.stamp

    def finish(status,cert,stage):
        if status=="YES" and cert["kind"]=="scanner" and number(cert["max_error_upper_mm"]) > p.epsilon:
            status="RELAXED"
        stats.update(stage=stage,elapsed_s=round(perf_counter()-start,6),
                     replay_s=round(stats["replay_s"],6))
        return dict(format="wedge-scan-1",problem_sha256=stamp,status=status,
                    margin_mm=str(margin),certificate=cert,run=stats)

    cert = _exclude(p)
    if cert:
        return finish("NO",cert,"necessary_condition")
    cert = flat(p) or (flat(target) if margin else None)
    if cert:
        return finish("YES",cert,"parallel_slabs")
    if compress:
        from .support import select, restrict, extend
        ids,h2,allowance = select(p,margin)
        stats["support_rows"] = len(ids)
        stats["original_rows"] = len(p.points)
        if len(ids)<len(p.points):
            core = restrict(p,ids)
            reduced = solve(core,seconds=max(0.,stop-perf_counter()),boxes=boxes,
                            margin=allowance,numeric=numeric,classic=classic)
            stats["support_run"] = reduced.pop("run")
            boxes -= sum(stats["support_run"].get(k,{}).get("visited",0)
                         for k in ("cover","fiber","prescreen"))
            if reduced["status"]=="NO":
                proof = dict(kind="support",rows=list(ids),proof=reduced)
                return finish("NO",proof,"support")
            if (reduced["status"] in ("YES","RELAXED")
                    and reduced["certificate"]["kind"]=="scanner"):
                cert = extend(target,reduced["certificate"],h2,uncapped=uncapped and bool(margin))
                if cert:
                    return finish("YES",cert,"support")
    if split:
        from . import fiber_cover
        if ((p.epsilon==0 or uncapped or (p.times and len(set(p.times))<len(p.times)))
                and (uncapped or perf_counter()<stop)):
            from . import algebraic
            orbit = algebraic.orbit(p)
            if orbit:
                return finish("YES",dict(kind="algebraic",proof=orbit),"orbit")
        if boxes>1 and perf_counter()<stop and any(
                abs(a)>65 for point in p.points for a in point):
            status,cert,report = fiber_cover.search(p,1,stop)
            stats["prescreen"] = report
            boxes -= report["visited"]
            if status=="NO":
                return finish(status,cert,"fiber_cover")
    stats["preprocessing_s"] = round(perf_counter()-start,6)
    if numeric and perf_counter()<stop:
        cutoff = start+seconds*(.8 if boxes else 1.)
        try:
            for stage,x,t in _discovery(target,cutoff,split):
                stats["candidates"] += 1
                mark = perf_counter()
                try:
                    cert = witness(target,x,t,_precision(target))
                except (ValueError,OverflowError):
                    cert = None
                if not cert and split and (p.epsilon<=number("1e-8")
                                            or len(set(t))<len(t)):
                    from . import contact
                    cert = contact.certify(p,x,cutoff)
                    stage = "contact_box"
                stats["replay_s"] += perf_counter()-mark
                if cert:
                    return finish("YES",cert,stage)
                if perf_counter()>=cutoff:
                    break
        except (ImportError,ValueError,ArithmeticError,RuntimeError) as exc:
            # A failed accelerator is never an exclusion.
            stats["numeric_warning"] = f"{type(exc).__name__}: {exc}"
    if construct or uncapped:
        pair = guaranteed(target)
        if pair is not None:
            bits = max(96,_precision(target))
            while True:
                cert = witness(target,*pair,bits)
                if cert:
                    return finish("YES",cert,"rational_construction")
                bits *= 2
    stats["before_cover_s"] = round(perf_counter()-start,6)
    if uncapped and assigned and p.prior=="october" and not margin:
        from . import october
        result = october.decide(p)
        if not october.check(p,result):
            raise ArithmeticError("algebraic proof failed replay")
        return finish(result["status"],dict(kind="october",proof=result),"october_exact")
    if split and boxes>1 and perf_counter()<stop:
        status,cert,report = fiber_cover.search(p,3*boxes//4,stop)
        stats["fiber"] = report
        boxes -= report["visited"]
        if status=="NO":
            return finish(status,cert,"fiber_cover")
    unbounded_cover = uncapped and bool(margin)
    status,cert,report = cover.search(p,inf if unbounded_cover else boxes,inf if unbounded_cover else stop,
                                     target=target)
    stats["cover"] = report
    if status=="UNKNOWN":
        if uncapped and split and not margin:
            from . import algebraic
            result = algebraic.decide(p)
            if result["status"] not in ("YES","NO") or not algebraic.verify(p,result):
                raise ArithmeticError("December algebraic proof failed replay")
            return finish(result["status"],dict(kind="algebraic",proof=result),"december_exact")
        stats["limit"] = "boxes" if report["visited"]>=boxes else "seconds"
    return finish(status,cert,"interval_cover")


def verify(p,receipt,*,margin=0):
    """Recompute the mathematical evidence, ignoring nonbinding run telemetry.

    The caller must supply any allowed margin independently. An UNKNOWN
    receipt is never a proof. As for solving, use trusted resource limits
    when processing external files. A cover proof redoes all outer work.
    """
    try:
        margin = number(margin)
        if (receipt["format"]!="wedge-scan-1" or receipt["problem_sha256"]!=p.stamp
                or margin<0 or receipt["margin_mm"]!=str(margin)):
            return False
        cert = receipt["certificate"]
        status = receipt["status"]
        if cert["kind"]=="algebraic":
            from . import algebraic
            return (status in ("YES","NO") and cert["proof"]["status"]==status
                    and algebraic.verify(p,cert["proof"]))
        if cert["kind"]=="contact_box":
            from . import contact
            return status=="YES" and contact.verify(p,cert)
        if cert["kind"]=="fiber_cover":
            from . import fiber_cover
            return status=="NO" and fiber_cover.verify(p,cert)
        if cert["kind"]=="october":
            from . import october
            return (not margin and status in ("YES","NO") and cert["proof"]["status"]==status
                    and october.check(p,cert["proof"]))
        if status in ("YES","RELAXED"):
            if cert["kind"]!="scanner":
                return False
            bits = cert["bits"]
            if type(bits) is not int or bits<64:
                return False
            x = tuple(number(cert["scanner"][k]) for k in FIELDS)
            times = tuple(map(number,cert["timestamps"]))
            check = witness(_relax(p,margin),x,times,bits)
            if check is None or (status=="YES") != (number(check["max_error_upper_mm"])<=p.epsilon):
                return False
        elif status=="NO":
            if cert["kind"]=="support":
                from .support import restrict
                child = cert["proof"]
                return (child["status"]=="NO" and child["certificate"]["kind"]!="support"
                        and verify(restrict(p,cert["rows"]),child,margin=margin/3))
            if cert["kind"]=="cover":
                visited = cert["visited"]
                if type(visited) is not int or visited<1:
                    return False
                verdict,check,_ = cover.search(p,visited,inf,probe=False)
                if verdict!="NO":
                    return False
            else:
                check = _exclude(p)
        else:
            return False
        return check is not None and encode(check)==encode(cert)
    except (KeyError,TypeError,IndexError,ValueError,ArithmeticError,AttributeError):
        return False
