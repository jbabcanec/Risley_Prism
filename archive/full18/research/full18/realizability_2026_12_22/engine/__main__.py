"""Command-line interface. The last field 'run' is diagnostic only."""
import argparse
import json
import os
from pathlib import Path
from subprocess import SubprocessError

from . import load, solve, verify
from .problem import read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find or exclude one coupled three-prism scanner.")
    parser.add_argument("input",type=Path,help="JSON or x,y[,time] CSV")
    parser.add_argument("--prior",choices=["december","october"])
    parser.add_argument("--epsilon",help="maximum error per coordinate in native length units")
    parser.add_argument("--mode",choices=["timed","grid","free"])
    parser.add_argument("--deadline",help="last permissible time in seconds from phase zero")
    parser.add_argument("--unordered",action="store_false",dest="ordered",default=None,
                        help="allow a permutation of untimed readings")
    parser.add_argument("--margin",default="0",help="explicit extra error for RELAXED only")
    parser.add_argument("--seconds",type=float,default=5.,help="cooperative search budget (default 5)")
    parser.add_argument("--boxes",type=int,default=2048,help="outer node budget (default 2048)")
    parser.add_argument("--compress",action="store_true",
                        help="reduce assigned December rows before search, then replay the full clock")
    parser.add_argument("--no-numeric",action="store_true",help="disable floating-point proposals")
    parser.add_argument("--classic",action="store_true",
                        help="compare against the original 18-variable bounded search")
    parser.add_argument("--construct",action="store_true",
                        help="also run the exact disk construction if applicable, without a time cap")
    parser.add_argument("--uncapped",action="store_true",
                        help="continue without a resource bound, needs positive margin or assigned clock")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output","-o",type=Path,help="new receipt file, default stdout")
    output.add_argument("--verify",type=Path,help="check a receipt against this input")
    args = parser.parse_args(argv)
    try:
        p = load(args.input,epsilon=args.epsilon,prior=args.prior,deadline=args.deadline,
                 ordered=args.ordered,mode=args.mode)
        if args.verify:
            receipt = read_json(args.verify)
            ok = verify(p,receipt,margin=args.margin)
            print(json.dumps({"verified":ok,"status":receipt["status"] if ok else None}))
            return 0 if ok else 1
        # Keep dense small solves single threaded in the CLI process only.
        for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            os.environ[key] = "1"
        result = solve(p,seconds=args.seconds,boxes=args.boxes,margin=args.margin,
                       numeric=not args.no_numeric,construct=args.construct,uncapped=args.uncapped,
                       compress=args.compress,classic=args.classic)
        payload = json.dumps(result,indent=2,allow_nan=False)
        if args.output:
            with args.output.open("x",encoding="utf-8") as f:
                f.write(payload+"\n")
            print(json.dumps({k:result[k] for k in ("status","run")}))
        else:
            print(payload)
        return {"YES":0,"NO":0,"UNKNOWN":3,"RELAXED":4}[result["status"]]
    except (OSError,TypeError,ValueError,ArithmeticError,SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
