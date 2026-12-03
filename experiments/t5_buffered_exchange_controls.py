"""Exact synthetic controls; no optical imports, data, or inverse instances."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import hashlib
import json
import traceback


def run():
    checks = []

    def check(name, condition):
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    def bounds(points):
        return tuple(min(p[j] for p in points) for j in range(len(points[0]))), tuple(
            max(p[j] for p in points) for j in range(len(points[0]))
        )

    def distance(p, q):
        return max(abs(x-y) for x, y in zip(p, q))

    def compress(points):
        keep = set()
        for j in range(len(points[0])):
            keep.add(min(range(len(points)), key=lambda i: points[i][j]))
            keep.add(max(range(len(points)), key=lambda i: points[i][j]))
        return [points[i] for i in sorted(keep)]

    summaries = []

    def exchange(name, systems, a, b, compatible):
        d = len(systems[0])
        limit = 1 + (2*d*a)//(b-a)
        witnesses = [systems[0]]
        additions = 0
        while True:
            lower, upper = bounds(witnesses)
            if compatible:
                candidates = [p for p in systems if all(distance(p, w) <= a for w in witnesses)]
                center = candidates[0] if candidates else None
            else:
                center = tuple((l+u)/2 for l, u in zip(lower, upper))
                if max((u-l)/2 for l, u in zip(lower, upper)) > a:
                    center = None
            if center is None:
                if compatible:
                    check(name+" finite compatible failure is genuine", all(
                        any(distance(p, w) > a for w in witnesses) for p in systems
                    ))
                else:
                    check(name+" ambient failure is genuine", any(u-l > 2*a for l, u in zip(lower, upper)))
                status = "no_a_center"
                break
            check(name+f" center {additions} witnesses obey a", all(distance(center, w) <= a for w in witnesses))
            adversaries = [p for p in systems if distance(center, p) >= b]
            if not adversaries:
                check(name+" returned center strictly b accurate", all(distance(center, p) < b for p in systems))
                status = "strict_b_center"
                break
            adversary = min(adversaries, key=lambda p: (distance(center, p), p))
            old_width = sum(u-l for l, u in zip(lower, upper))
            witnesses.append(adversary)
            new_lower, new_upper = bounds(witnesses)
            new_width = sum(u-l for l, u in zip(new_lower, new_upper))
            check(name+f" progress {additions}", new_width-old_width >= b-a)
            witnesses = compress(witnesses)
            check(name+f" compression {additions}", bounds(witnesses) == (new_lower, new_upper) and len(witnesses) <= 2*d)
            additions += 1
            check(name+f" count {additions}", additions <= limit)
        summaries.append({"name": name, "dimension": d, "additions": additions, "bound": int(limit), "status": status})

    try:
        check("full18 a=.0009 b=.001 cap", 1+(2*18*F(9,10000))//F(1,10000) == 325)
        check("full18 witness compression cap", 2*18 == 36)
        check("full18 per-query type cap", 325+1 == 326)

        z = F(1,4)
        lower = F(-1,2)
        for k in range(16):
            check(f"minimax equality center {k}", z == (1+lower)/2)
            check(f"minimax equality empirical radius {k}", max(1-z, z-lower) == 1-z < 1)
            w = -1+z/2
            check(f"minimax equality adversary {k}", -1 < w < lower and z-w == 1+z/2 > 1)
            lower = w
            z /= 4

        line = [(F(k,8),) for k in range(-8,9)]
        triangle = [(F(0),F(0)), (F(2),F(0)), (F(1),F(2))]
        cloud = [(F(-2),F(0),F(1)),(F(0),F(1),F(-1)),(F(2),F(-1),F(0)),(F(1),F(1),F(1))]
        for label, points, a, b in [
            ("line tight",line,F(3,4),F(1)),
            ("line relaxed",line,F(1),F(9,8)),
            ("disconnected",triangle,F(11,10),F(6,5)),
            ("three axes",cloud,F(3,2),F(7,4)),
        ]:
            for compatible in (False, True):
                exchange(label+(" compatible" if compatible else " arbitrary"), points, a, b, compatible)
        embedded = [p+(F(0),)*16 for p in triangle]
        exchange("full18 synthetic disconnected", embedded, F(11,10), F(6,5), True)
        check("disconnected ambient radius", max(u-l for l,u in zip(*bounds(triangle)))/2 == 1)
        check("disconnected compatible radius", min(max(distance(z,w) for w in triangle) for z in triangle) == 2)
        check("noncompact strict center reaches supremum", all(abs(F(k,16)-1)<1 for k in range(1,32)))

        for numerator in range(1,7):
            tau=F(1)
            eps=F(1,2**numerator)
            for radius in (F(1,2),F(1),F(3,2)):
                if radius < tau-eps:
                    check(f"success gap implication {numerator}", radius <= tau-eps < tau)
                if radius > tau+eps:
                    check(f"obstruction gap implication {numerator}", radius > tau+eps > tau)
        error = None
    except Exception:
        error = traceback.format_exc()
    return {"passed": error is None and all(c["passed"] for c in checks), "check_count": len(checks),
            "checks": checks, "synthetic_exchange_runs": summaries, "error": error}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    result=run()
    sources=[Path(__file__), Path("paper/T5_BUFFERED_EXCHANGE_2026_09_17.md")]
    result["source_sha256"]={p.relative_to(Path.cwd()).as_posix() if p.is_absolute() else p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    result.update({"optical_forward_evaluations":0,"optical_inverse_decisions":0,"archive_reads":0,
                   "scope":"Exact rational synthetic set controls; no optical forward or inverse activity."})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x",encoding="utf-8",newline="\n") as handle:
        json.dump(result,handle,indent=2)
        handle.write("\n")
    print(json.dumps({"passed":result["passed"],"check_count":result["check_count"],"output":str(output)}))
    raise SystemExit(0 if result["passed"] else 1)
