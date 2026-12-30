"""Small exact controls for the quadratic LP outer relaxation; no optics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import sys,json,hashlib,time,threading
from pathlib import Path
from fractions import Fraction as F
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.poly_dual import replay_bound


def main():
    start=time.monotonic()
    x,y=P.variable(0),P.variable(1)
    graph=SimpleNamespace(variable_names=['x','y'],equalities=[],inequalities=[
        Constraint('product_lower',x*y-F(81,100),'ge')])
    lp=build_relaxation(graph,[(0,1),(0,1)])
    proof=lp.propose_bound(0,sense='lower',time_limit=2)
    assert proof['certificate']['verified']
    # x=(1+z)/2; therefore the exact original lower bound must be >=.81.
    value=F(**{k:int(v) for k,v in proof['certificate']['exact_bound'].items()})
    assert (1+value)/2>=F(81,100)-F(1,10**12)
    assert (1+value)/2<=F(81,100)
    witness=lp.normalized_witness([F(81,100),F(1)])
    assert all(sum(v*witness[i] for i,v in row.items())<=rhs
               for row,rhs in zip(lp.ub_rows,lp.ub_rhs))
    assert all(lo<=v<=hi for v,(lo,hi) in zip(witness,lp.bounds))
    upper=lp.propose_bound(0,sense='upper',time_limit=2)
    assert F(**{k:int(v) for k,v in upper['certificate']['exact_bound'].items()})>=1
    # x>=.8 and x^2<=.25 is impossible; endpoint square tangent detects it.
    bad=SimpleNamespace(variable_names=['x'],equalities=[],inequalities=[
        Constraint('lower',x-F(4,5),'ge'),Constraint('square_upper',F(1,4)-x*x,'ge')])
    bad_lp=build_relaxation(bad,[(0,1)])
    excluded=bad_lp.propose_exclusion(time_limit=2)
    assert excluded['certificate']['bound']<0
    for row in (proof,upper,excluded):
        replay=replay_bound(row['certificate']['witness'])
        assert replay['exact_bound']==row['certificate']['exact_bound']
    report=dict(passed=True,seconds=time.monotonic()-start,
        controls=['bilinear_lower_bound','exact_feasible_rank_one_witness',
                  'upper_bound_sign','inconsistent_square_region','serialized_exact_replay'],
        sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                 ['risley_lattice/polynomial_lp.py','risley_lattice/poly_dual.py',
                  'experiments/polynomial_lp_check.py']},
        lower=proof,upper=upper,excluded=excluded,
        scope='Small rational polynomial controls; no optical model or inverse run')
    path=ROOT/'experiments/results/algebraic_2026_09_16/polynomial_lp_check.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seconds=report['seconds'],lower_native=float((1+value)/2))))


if __name__=='__main__':
    watchdog=threading.Timer(30,lambda:os._exit(124));watchdog.daemon=True;watchdog.start()
    try:main()
    finally:watchdog.cancel()
