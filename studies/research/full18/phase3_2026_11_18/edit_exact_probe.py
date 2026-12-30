"""Test whether the local separating rows can give an unrestricted algebraic result."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from local_checks import HERE, EPS, inputs
from decide_workpiece import CLOCK20, graph_on_rows
from decision_backend import _solve_graph


def query(rows, seconds):
    _,pairs = inputs()
    start = monotonic()
    graph = graph_on_rows(CLOCK20,pairs,EPS,rows)
    status,payload = _solve_graph(graph,start+seconds)
    return {"rows":rows,"atoms":len(graph.atoms),"variables":len(graph.variables),
            "external_solver_status":status,"reason":str(payload) if status=="pending" else None,
            "seconds":monotonic()-start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--worker",action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(query(*json.load(sys.stdin))))
    else:
        saved = json.loads((HERE/"local_edit_result.json").read_text(encoding="utf8"))
        tests = []
        for label,weights in (("narrow",saved["narrow_cell"]["weights"]),("larger",saved["weights"])):
            rows = sorted({int(i)//2 for i in weights})
            assert 97 in rows
            try:
                child = subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--worker"],
                                       input=json.dumps([rows,30]),text=True,capture_output=True,
                                       timeout=40,check=True)
                result = json.loads(child.stdout)
            except subprocess.TimeoutExpired:
                result = {"rows":rows,"external_solver_status":"external 40-second wall limit"}
            tests.append({"support":label,**result})
            print(label,len(rows),result["external_solver_status"],flush=True)
        if args.output:
            args.output.write_text(json.dumps(tests,indent=2)+"\n",encoding="utf8")
