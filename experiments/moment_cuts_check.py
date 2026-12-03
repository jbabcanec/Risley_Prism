"""Bounded exact controls for moment cuts and degree-two constraint products.

No optical model evaluations. One baseline and at most three cut rounds on a
one-variable polynomial; exact rational witness checks for a separate small
three-variable graph. Hard wall limit 60 seconds, LP limit 3 seconds each.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import itertools
import json
from pathlib import Path
import sys
import threading
import time
from fractions import Fraction as F
from types import SimpleNamespace

START=time.monotonic()
WATCHDOG=threading.Timer(60.,lambda:os._exit(124))
WATCHDOG.daemon=True;WATCHDOG.start()
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.poly_dual import exact_rational,encode_rational,replay_bound
from risley_lattice.moment_cuts import (
    add_moment_variables,moment_matrix,exact_rank_one_cut,separate_moment_cuts,
    append_moment_cuts,replay_rank_one_cut,add_linear_constraint_products)


def _json(value):
    if isinstance(value,F):return encode_rational(value)
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def main():
    controls=[]
    def check(name,predicate,**details):
        assert predicate,name
        controls.append(dict(name=name,passed=True,**details))
    def feasible(lp,original):
        lifted=lp.normalized_witness(original)
        return (all(lower<=value<=upper for value,(lower,upper) in zip(lifted,lp.bounds))
                and all(sum(c*lifted[i] for i,c in row.items())==rhs for row,rhs in zip(lp.eq_rows,lp.eq_rhs))
                and all(sum(c*lifted[i] for i,c in row.items())<=rhs for row,rhs in zip(lp.ub_rows,lp.ub_rhs)))
    def prove(lp):
        result=lp.propose_bound(0,sense='upper',time_limit=3.)
        assert result['proposal']['success']
        certificate=result['certificate']
        assert replay_bound(json.loads(json.dumps(certificate['witness'])))['exact_bound']==certificate['exact_bound']
        return result,exact_rational(certificate['exact_bound'])

    x=P.variable(0)
    square=SimpleNamespace(variable_names=['x'],equalities=[],inequalities=[Constraint('square_upper',F(1,4)-x*x,'ge')])
    baseline=build_relaxation(square,[(0,1)])
    base_result,base_upper=prove(baseline)
    native_base=baseline.centers[0]+baseline.scales[0]*base_upper
    check('unit_interval_already_sharp',F(1,2)<=native_base<=F(1,2)+F(1,10**12))
    check('unit_interval_boundary_witness',feasible(baseline,[F(1,2)]))

    lp=build_relaxation(square,[(-1,1)])
    setup=add_moment_variables(lp,[[0]])
    initial,initial_upper=prove(lp)
    check('symmetric_interval_initial_bound',F(1,2)<initial_upper<=F(5,8)+F(1,10**12))
    rounds=[]; current=initial; previous=initial_upper
    for number in range(1,4):
        cuts=separate_moment_cuts(lp,current['solution'],[[0]],max_cuts=1,
                                  max_cuts_per_bag=1,max_bags=1,negativity_tol=0.)
        if not cuts:break
        for cut in cuts:
            replay_rank_one_cut(lp,json.loads(json.dumps(cut['witness'])))
        append_moment_cuts(lp,cuts)
        check(f'round_{number}_both_boundary_witnesses',feasible(lp,[F(1,2)]) and feasible(lp,[F(-1,2)]))
        current,upper=prove(lp)
        check(f'round_{number}_certified_bound',F(1,2)<=upper<=previous+F(1,10**12))
        rounds.append(dict(round=number,cuts=[cut['witness'] for cut in cuts],
                           exact_upper=encode_rational(upper),upper_float=float(upper),result=current))
        previous=upper
    check('rank_one_cuts_strictly_tighten',bool(rounds) and previous<initial_upper and previous-F(1,2)<F(1,10000))

    # Linear equality support {x,y} fits two repeated bags. A separate bag adds
    # only the y*z product: no unauthorized x*z product is needed or introduced.
    x,y,z=P.variable(0),P.variable(1),P.variable(2)
    graph=SimpleNamespace(variable_names=['x','y','z'],equalities=[Constraint('balance',x+y,'eq')],
                          inequalities=[Constraint('x_cap',F(1,3)-x,'ge'),Constraint('y_cap',F(1,5)-y,'ge')])
    closure_lp=build_relaxation(graph,[(-1,1)]*3)
    bags=[[0,1],[1,0],[1,2]]
    products=add_moment_variables(closure_lp,bags)
    check('bag_products_added_once',products['added_variables']==5 and (0,2) not in closure_lp.products)
    check('repeat_product_fill_is_idempotent',add_moment_variables(closure_lp,bags)['added_variables']==0)
    closure=add_linear_constraint_products(closure_lp,bags)
    check('expected_ideal_and_rlt_rows',closure['added_equalities']==2 and closure['added_inequalities']==10)
    repeated=add_linear_constraint_products(closure_lp,bags)
    check('closure_deduplicates_and_does_not_recurse',repeated['added_equalities']==0 and repeated['added_inequalities']==0)
    truths=[[a,-a,b] for a,b in itertools.product((F(-1,5),F(0),F(1,5)),(F(-1),F(0),F(1)))]
    check('all_exact_feasible_witnesses_retained',all(feasible(closure_lp,truth) for truth in truths))
    vector=[F(1,3),F(-5,7),F(2,11)]
    row,rhs=exact_rank_one_cut(closure_lp,[0,1],vector)
    identities=[]
    for truth in truths:
        lifted=closure_lp.normalized_witness(truth)
        actual=rhs-sum(c*lifted[i] for i,c in row.items())
        expected=(vector[0]+vector[1]*truth[0]+vector[2]*truth[1])**2
        identities.append(actual==expected and actual>=0)
    check('rank_one_identity_exact_at_rational_witnesses',all(identities))
    proposal=np.zeros(len(closure_lp.names));proposal[0]=.9
    matrix=moment_matrix(closure_lp,proposal,[0,1])
    check('numeric_moment_matrix_symmetric',np.array_equal(matrix,matrix.T) and matrix[0,0]==1.)
    capped=separate_moment_cuts(closure_lp,proposal,bags,max_cuts=1,max_cuts_per_bag=1,max_bags=1)
    check('separation_caps_and_exact_violation',len(capped)==1 and exact_rational(capped[0]['exact_violation'])>0)
    append_moment_cuts(closure_lp,capped)
    check('separated_cut_preserves_exact_feasible_witnesses',all(feasible(closure_lp,truth) for truth in truths))
    tampered=json.loads(json.dumps(capped[0]['witness']));tampered['rhs']=encode_rational(-1)
    try:replay_rank_one_cut(closure_lp,tampered)
    except ValueError:check('tampered_cut_rejected',True)
    else:raise AssertionError('Tampered cut accepted')
    capped_lp=build_relaxation(graph,[(-1,1)]*3);add_moment_variables(capped_lp,bags)
    capped_closure=add_linear_constraint_products(capped_lp,bags,max_new_rows=1)
    check('closure_row_cap',capped_closure['capped'] and capped_closure['added_equalities']==1 and capped_closure['added_inequalities']==0)

    payload=dict(complete=True,controls=controls,initial=initial,baseline=base_result,
                 moment_setup=setup,rounds=rounds,initial_upper=float(initial_upper),
                 final_upper=float(previous),closure_setup=products,closure=closure,
                 closure_statistics=closure_lp.statistics(),separation_witnesses=[cut['witness'] for cut in capped],
                 elapsed_seconds=time.monotonic()-START,hard_budget_seconds=60,lp_time_limit_seconds=3,
                 numerical_lp_solves=2+len(rounds),optical_model_evaluations=0,
                 source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                                ('risley_lattice/moment_cuts.py','risley_lattice/polynomial_lp.py',
                                 'risley_lattice/poly_dual.py','experiments/moment_cuts_check.py')},
                 scope='Finite rank-one PSD outer cuts and degree-two ideal/RLT products; no full SDP optimum or optical inverse claim')
    output=ROOT/'experiments/results/algebraic_2026_09_16/moment_cuts.json'
    output.write_text(json.dumps(payload,default=_json,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(controls_passed=len(controls),rounds=len(rounds),
                         initial_upper=float(initial_upper),final_upper=float(previous),
                         seconds=payload['elapsed_seconds'],output=str(output))))


if __name__=='__main__':
    try:main()
    finally:WATCHDOG.cancel()
