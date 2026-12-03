"""Small real backend checks before applying it to the optical problem."""
from pathlib import Path
import json
import os
import subprocess
from run_dreal import run, binary, runtime

HERE = Path(__file__).resolve().parent
DEST = HERE/'dreal_controls'
DEST.mkdir(exist_ok=True)
cases = {
    'trig_unsat': ('(declare-fun x () Real)\n(assert (and (>= x 0) (<= x 1)))\n(assert (> (sin x) 2))', 'UNSAT'),
    'trig_sat': ('(declare-fun x () Real)\n(assert (and (>= x 0) (<= x 1)))\n(assert (= (sin x) 0.5))', 'DELTA_SAT_UNRESOLVED'),
    'sqrt_unsat': ('(declare-fun x () Real)\n(assert (and (>= x 0) (<= x 1)))\n(assert (> (sqrt x) 2))', 'UNSAT'),
    'dummy_inline_sat': ('(declare-fun x () Real)\n(define-fun square ((dummy Real)) Real (* x x))\n(assert (and (>= x 1) (<= x 2)))\n(assert (= (square 0) 2))', 'DELTA_SAT_UNRESOLVED'),
    'decimal_interval_sat': ('(declare-fun x () Real)\n(assert (= (* 10 x) 1))\n(assert (= x 0.1))', 'DELTA_SAT_UNRESOLVED'),
}
results = {}
for name, (body, expected) in cases.items():
    query = DEST/(name+'.smt2')
    query.write_text('(set-logic QF_NRA)\n'+body+'\n(check-sat)\n(exit)\n')
    result = run(query, seconds=10, extra=['--model'])
    (DEST/(name+'.json')).write_text(json.dumps(result, indent=2))
    results[name] = dict(status=result['status'], expected=expected,
                         passed=result['status']==expected,
                         seconds=result['elapsed_seconds'])
    print(name, result['status'], result['stdout'][:400], result['stderr'][:400], flush=True)
env = dict(os.environ, LD_LIBRARY_PATH=runtime['ld_library_path'])
help_run = subprocess.run([str(binary), '--help'], env=env, capture_output=True, text=True)
(HERE/'runtime/dreal_help.txt').write_text(help_run.stdout+help_run.stderr)
(DEST/'summary.json').write_text(json.dumps(results, indent=2))
assert all(result['passed'] for result in results.values())
