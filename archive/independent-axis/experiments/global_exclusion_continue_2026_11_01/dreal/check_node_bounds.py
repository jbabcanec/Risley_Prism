"""Independent high-precision point replay of all emitted node bounds.

This is a diagnostic at the saved blind fit. The mathematical outer-bound
argument is the imported full-prior caps plus exact rational interval rules.
No generating parameters or fitted parameter neighborhood is read.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import mpmath as mp
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from native_smt import build_query,NATIVE_NAMES
from validate_native import candidate_control


def high_precision(query,x):
    mp.mp.dps=100
    def q(value):
        value=F(value);return mp.mpf(value.numerator)/value.denominator
    values=dict(zip(NATIVE_NAMES,map(q,x)));values.update(pi_aux=mp.pi,degree_aux=mp.pi/180)
    def get(name):
        if name in values:return values[name]
        return -q(F(name[3:-1])) if name.startswith('(- ') else q(F(name))
    for row in query['definitions']:
        a=[get(v) for v in row['children']];op=row['op']
        if op=='+':v=mp.fsum(a)
        elif op=='*':v=mp.fprod(a)
        elif op=='-':v=a[0]-a[1]
        elif op=='/':v=a[0]/a[1]
        else:v={'sin':mp.sin,'cos':mp.cos,'tan':mp.tan,'sqrt':mp.sqrt}[op](*a)
        values[row['name']]=v
    failures=[]
    for row in query['node_enclosures']:
        lo,hi=q(F(*row['lower'])),q(F(*row['upper']));v=values[row['name']]
        if not lo<=v<=hi:failures.append(dict(name=row['name'],value=str(v),lower=str(lo),upper=str(hi)))
    return failures


if __name__=='__main__':
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text())
    x=json.loads(record_path.with_name('candidate.json').read_text())['result']['parameters']
    checks=[]
    for label,indices in [('1',(0,)),('6',(0,1,2,50,100,199))]:
        query=build_query(record,x,indices=indices,encoding='equality',margin_bounds=True)
        failures=high_precision(query,x)
        assert not failures,failures
        path=HERE/f'native_candidate_{label}_v4.smt2'
        digest=candidate_control(query,x,path)
        checks.append(dict(samples=list(indices),bounded_nodes=len(query['node_enclosures']),
            finite_bounds_for_every_node=len(query['node_enclosures'])==len(query['definitions']),
            point_within_all_bounds=True,precision_decimal_digits=100,
            control_path=str(path.relative_to(ROOT)),control_sha256=digest))
    result=dict(checks=checks,source_hashes=query['source_hashes'],
        diagnostic_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        original_prior=True,truth_read=False,global_recovery_proved=False,
        scope='100-digit numerical diagnostic; all node bounds derive from exact interval operations and cited original-prior theorem constants')
    (HERE/'node_bound_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(checks))
