"""Exact backend checks of compact constants and strict native-window edges."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys,json,hashlib
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from risley_lattice import global_decision as G
from risley_lattice.exact_real_backend import solve_smt2
HERE=Path(__file__).resolve().parent
rows=[]

def check(name,text,expected):
    result=solve_smt2(text,logic='QF_NRA',timeout_ms=2000,memory_mb=256,hard_wall_seconds=4)
    row=dict(name=name,expected=expected,passed=result['status']==expected,
             query_sha256=hashlib.sha256(text.encode()).hexdigest(),result=result)
    (HERE/(name+'.smt2')).write_bytes(text.encode('utf-8'))
    rows.append(row)
    print(json.dumps(dict(name=name,status=result['status'],passed=row['passed'])),flush=True)

for fraction,identity,label in ((F(1,4),'(= c 1)','quarter_turn_tangent'),
                                 (F(1,6),'(= (* 3 c c) 1)','sixth_turn_tangent')):
    c=G._compact_tangent_constant('c',fraction)
    text='\n'.join(['(set-logic QF_NRA)']+[f'(declare-fun {s} () Real)' for s in c['declarations']]+
                   [f'(assert {a})' for a in c['assertions']]+[f'(assert (not {identity}))'])+'\n'
    check(label,text,'unsat')

center=[F(0)]*9+[F(3,2)]*3+[F(125),F(17,2)]+[F(0)]*4
broad=[F(7,2)]*3+[F(18)]*6+[F(1,2)]*3+[F(75),F(13,2),F(25),F(25),F(5),F(5)]
for index,tau,label in ((0,F(5,2),'speed'),(3,F(15),'wedge'),(6,F(15),'phase'),
                         (14,F(15),'beam'),(12,F(1),'distance')):
    tol=broad[:];tol[index]=tau
    context=G._inputs([[F(0),F(0)]],F(0),center,tol,None,None,G.GRID)
    mapping={r['transformed_name']:r['transformed_name'] for r in context['prior']['coordinates']}
    constants=G._NativeConstants('edge')
    exterior,sides=G._window(context,mapping,constants)
    name=context['prior']['coordinates'][index]['transformed_name']
    upper=constants.value(index,center[index]+tau)
    preamble=['(set-logic QF_NRA)',f'(declare-fun {name} () Real)']+constants.declarations+constants.assertions
    check(label+'_boundary_inside','\n'.join(preamble+[f'(assert (= {name} {upper}))',f'(assert {exterior})'])+'\n','unsat')
    check(label+'_beyond_outside','\n'.join(preamble+[f'(assert (= {name} (+ {upper} (/ 1 1000))))',f'(assert {exterior})'])+'\n','sat')

summary=dict(all_passed=all(r['passed'] for r in rows),
             completed_expected_decisions=sum(r['passed'] for r in rows),
             unresolved_controls=[r['name'] for r in rows if r['result']['status']=='unknown'],
             contradictory_decisions=[r['name'] for r in rows if r['result']['status'] in ('sat','unsat') and not r['passed']],
             checks=rows,
             source_sha256=hashlib.sha256((ROOT/'risley_lattice/global_decision.py').read_bytes()).hexdigest())
(HERE/'predicate_checks.json').write_text(json.dumps(summary,indent=2))
assert not summary['contradictory_decisions']
