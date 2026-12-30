"""Retry all unresolved inputs from the paired run using the default budget."""
import json
import os
import sys
from pathlib import Path
from .compare import run, suite


def main():
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[k]="1"
    here = Path(__file__).resolve().parent
    previous = json.loads((here/"paired_results.json").read_text(encoding="utf-8"))
    cases = {r["name"]:r for r in previous["records"]
             if any(t["status"]=="UNKNOWN" for t in r["split"])}
    results = []
    for name,p,_ in suite():
        if name in cases:
            if p.stamp!=cases.pop(name)["problem_sha256"]:
                raise ValueError("different input for "+name)
            m,r = run(p,False,5.)
            print(name,m["status"],m["search_ms"],file=sys.stderr,flush=True)
            results.append(dict(name=name,problem_sha256=p.stamp,trial=m,receipt=r))
    if cases:
        raise ValueError("missing inputs")
    print(json.dumps(dict(seconds=5,records=results),indent=2))


if __name__=="__main__":
    main()
