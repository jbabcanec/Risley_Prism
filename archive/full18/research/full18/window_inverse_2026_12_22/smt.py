"""Send one generated query to the isolated local Z3 executable.

SAT and UNSAT are backend reports. No independent proof or physical
witness is asserted by this interface. A timeout or error gives UNKNOWN.
"""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
import subprocess
from time import monotonic

from . import equations as eq
from research.full18.realizability_2026_12_22.engine.problem import read_json,number

Z3=Path(__file__).resolve().parents[3]/".codex-deps"/"z3_exact"/"bin"/"z3.exe"


def _version(out):
    if isinstance(out,bytes):
        out=out.decode("ascii",errors="replace")
    v=re.search(r'\(:version "([^"]+)"\)',out or "")
    return v[1] if v else None


def _run(formula,budget_ms,series=None):
    if type(budget_ms)!=int or not 0<budget_ms<2**31:
        raise ValueError("expected a positive finite millisecond budget below 2**31")
    data=formula.encode("ascii")
    request=b"(get-info :version)\n"+data+b"\n(get-info :reason-unknown)\n"
    header=dict(solver="Z3",budget_ms=budget_ms,formula_sha256=sha256(data).hexdigest(),
                formula_bytes=len(data),independently_verified=False)
    start=monotonic()
    def outcome(out,reason,status="UNKNOWN"):
        return dict(header,status=status,reason=reason,version=_version(out),
                    elapsed_ms=round(1000*(monotonic()-start),3))
    # The child has its own resource timer. The outer timer also limits
    # parsing, native cleanup and any failure to honor the internal timer.
    inner=max(1,9*budget_ms//10)
    try:
        p=subprocess.run([str(Z3),"-smt2","-in",f"-t:{inner}"],input=request,
                         capture_output=True,timeout=budget_ms/1000)
    except subprocess.TimeoutExpired as exc:
        return outcome(exc.stdout,"process_deadline")
    except OSError as exc:
        return outcome(None,"solver_unavailable_"+type(exc).__name__)
    out=p.stdout.decode("ascii",errors="replace")
    lines=[s.strip() for s in out.splitlines() if s.strip()]
    statuses=[x for x in lines if x in ("sat","unsat","unknown")]
    if (p.returncode or p.stderr.strip() or len(statuses)!=(len(series) if series else 1) or
            not _version(out) or "(error" in out or
            any(x not in statuses and not x.startswith(("(:version ","(:reason-unknown "))
                for x in lines)):
        return outcome(out,"solver_error_or_unrecognized_output")
    if series:
        checks=[dict(test=name,expected=expected,status=found.upper())
                for (name,expected),found in zip(series,statuses)]
        failed=next((r for r in checks if r["status"]!="UNKNOWN" and
                     r["status"]!=r["expected"]),None)
        missing=next((r for r in checks if r["status"]=="UNKNOWN"),None)
        status="FAIL" if failed else ("UNKNOWN" if missing else "PASS")
        reason=(failed or missing or {}).get("test")
        return dict(outcome(out,reason,status),queries=checks)
    if statuses[0]=="unknown":
        reason=re.search(r'\(:reason-unknown "([^"]*)"\)',out)
        return outcome(out,reason[1] if reason and reason[1] else "solver_unknown")
    return outcome(out,None,statuses[0].upper())


def decide(points,eps,eta=0,at_most=3,*,direction=None,direction_bound=None,budget_ms=1000):
    """Run a generated formula. The budget is for Z3, excluding compilation.

    'continuous' and 'integer' are exact at eps in the named class.
    'integer_gap' and 'gap' cover free directions. UNSAT excludes eps and
    SAT allows eps+eta, subject to solver correctness and the transfer proof.
    """
    if direction is not None:
        direction=tuple(direction)
    spec=eq.plan(eps,eta,at_most,direction,direction_bound=direction_bound)
    query=eq.compile_smt(points,eps,eta,at_most,direction=direction,direction_bound=direction_bound)
    response=_run(query,budget_ms)
    e=number(eps)
    g=number(eta) if spec["mode"] in ("gap","integer_gap") else 0
    response.update(mode=spec["mode"],at_most=at_most,
                    direction=spec.get("direction"),direction_bound=spec.get("bound"),
                    comparison_mm=str(spec["allowance"]),
                    sat_allowance_mm=str(e+g),unsat_excludes_mm=str(e))
    return response


def _scanner(settings):
    """Read a rational midpoint chart. Check all static December constraints."""
    def vector(key,n):
        row=settings[key]
        if len(row)!=n or isinstance(row,(str,bytes)):
            raise ValueError("wrong vector dimension")
        return tuple(map(number,row))
    d=settings["direction"]
    if d is None:
        raise ValueError("expected signed integer directions")
    d=eq.plan(0,0,3,direction=d)["direction"]
    screen,gap,cut=(number(settings[key]) for key in ("screen","gap","cut"))
    tx,ty=vector("tilt",2)
    bx,by=vector("source",2)
    sx,sy=vector("shift",2)
    if not (20<=screen<=200 and 1<=2*gap<=30 and -1<=cut<=1 and
            max(abs(bx),abs(by))<=5):
        raise ValueError("invalid geometry or arc")
    for t in (tx,ty):
        if 25*abs(t)>1 or sum((-1)**j*comb(45,2*j)*t**(2*j) for j in range(23))<0:
            raise ValueError("invalid launch slope")
    g=dict(screen=screen,gap=gap,tx=tx,ty=ty,bx=bx,by=by,shiftx=sx,shifty=sy)
    initial=[]
    count=0
    if len(settings["home"])!=3:
        raise ValueError("expected three face vectors")
    for i,(face,n) in enumerate(zip(settings["home"],vector("indices",3)),1):
        if isinstance(face,(str,bytes)) or len(face)!=2:
            raise ValueError("expected two face components")
        a,b=map(number,face)
        r=a*a+b*b
        if not (r<=1 and 5*(1-r)**2>=4 and 20<=20*n<=31 and (not r or n>1)):
            raise ValueError("invalid wedge")
        count+=int(r>0)
        initial.append((eq.lit(a),eq.lit(b)))
        g[f"n{i}"]=n
    if not count:
        raise ValueError("expected at least one active wedge")
    return d,g,initial,cut


def _arc_batches(p,e,settings):
    d,glob,initial,cut=_scanner(settings)
    graph=eq._Graph()
    c,s=graph.pair("arc")
    graph.rules.extend([f"(= {eq._norm(c,s)} 1)",f"(>= {c} {eq.lit(cut)})"])
    slopes=eq._fixed_direction(graph,initial,(c,s),d)
    fails=[]
    x,y=eq._spot(graph,slopes,fails)
    header=["(set-logic QF_NRA)"]
    header.extend(f"(define-fun {k} () Real {eq.lit(z)})" for k,z in glob.items())
    header.extend(f"(declare-fun {k} () Real)" for k in graph.variables)
    preamble=header[:]
    series=[]
    def emit(name,expected,expression):
        series.append((name,expected))
        header.extend(["(push 1)","(assert "+expression+")",
             "(check-sat-using (then simplify solve-eqs simplify qfnra-nlsat))","(pop 1)"])
    def near(a,b):
        xx=f"(- {x} {eq.lit(a)})"
        yy=f"(- {y} {eq.lit(b)})"
        return f"(<= {eq._norm(xx,yy)} {eq.lit(e*e)})"
    covered=eq._many("or",(near(*v) for v in p))
    # Split all first-failure queries before elimination so every deterministic
    # prefix remains a conjunction and no invalid ray can disappear.
    start=0
    for j,(lo,fail) in enumerate(fails):
        header.extend("(assert "+r+")" for r in graph.rules[start:lo])
        emit(f"guard_{j}","UNSAT",fail)
        start=lo
    yield "\n".join(header)+"\n",series
    header=preamble
    series=[]
    header.extend("(assert "+r+")" for r in graph.rules)
    emit("entire_arc","UNSAT",f"(not {covered})")
    for i,v in enumerate(p):
        emit(f"target_{i}","SAT",near(*v))
    yield "\n".join(header)+"\n",series


def check_arc(points,eps,settings,*,budget_ms=3000):
    """Exact fixed-chart questions under one time budget, no gap.

    PASS and FAIL are solver reports, not independently checked proofs.
    See compiler.md for settings and the two quantified directions.
    """
    if type(budget_ms)!=int or not 0<budget_ms<2**31:
        raise ValueError("bad budget")
    p=eq.translation._cloud(points)
    e=number(eps)
    if not p or e<0:
        raise ValueError("expected a nonempty cloud and nonnegative tolerance")
    batches=[]
    start=monotonic()
    def done(status,reason):
        return dict(status=status,reason=reason,epsilon_mm=str(e),
                    solver="Z3",version=batches[0]["version"] if batches else None,
                    independently_verified=False,batches=batches,budget_ms=budget_ms,
                    elapsed_ms=round(1000*(monotonic()-start),3))
    for query,series in _arc_batches(p,e,settings):
        left=budget_ms-int(1000*(monotonic()-start))
        if left<=0:
            return done("UNKNOWN","deadline")
        report=_run(query,left,series)
        batches.append(report)
        if report["status"]!="PASS":
            return done(report["status"],report["reason"])
    return done("PASS",None)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points",type=Path)
    ap.add_argument("--eps",required=True)
    ap.add_argument("--eta",default="0")
    ap.add_argument("--at-most",type=int,choices=(1,2,3),default=3)
    ap.add_argument("--budget-ms",type=int,default=1000)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--scanner",type=Path,help="check a fixed rational arc at eps")
    group.add_argument("--direction",type=int,nargs=3)
    group.add_argument("--direction-bound",type=lambda s:s if s=="auto" else int(s))
    a=ap.parse_args()
    p=read_json(a.points,decimal=True)
    if a.scanner:
        if number(a.eta)!=0 or a.at_most!=3:
            ap.error("fixed arcs are checked at eps without a count ceiling or gap")
        report=check_arc(p,a.eps,read_json(a.scanner,decimal=True),budget_ms=a.budget_ms)
    else:
        report=decide(p,a.eps,a.eta,a.at_most,direction=a.direction,
                      direction_bound=a.direction_bound,budget_ms=a.budget_ms)
    print(json.dumps(report,indent=2))
