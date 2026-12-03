"""One bounded joint-wedge objective on the full prior; three LP proposals max.

No coordinate recovery, truth input, or archived population run. Saved data
are read as exact binary64 rationals. Analytic excursion cuts are NOT supplied
to this numerical diagnostic, so their strength is evaluated independently.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, json, gzip, hashlib, time, threading
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.highs_proposals import PersistentLP
from risley_lattice.moment_cuts import (add_moment_variables,add_linear_constraint_products,
    separate_moment_cuts,append_moment_cuts)
from risley_lattice.poly_dual import exact_rational,encode_rational
from experiments.projective_global_bounds import compact_result,export_lp


def main():
    started=time.monotonic();folder=ROOT/'experiments/results/algebraic_2026_09_16'
    data_path=folder/'projective_global_m10.json'
    saved=json.loads(data_path.read_text()); y=np.asarray(saved['observations']); eta=F(1,10**6)
    g=build_reduced_transfer_graph(10)
    squares=[Polynomial.variable(g.variable_names.index(f'a2_{i}')) for i in range(3)]
    objective=g._assign_bounded('wedge_energy',sum(squares,Polynomial.constant(0)),(0,F(1,3)))
    objective_index=g._index(objective)
    data=g.observation_constraints(y,eta);bounds=g.tightened_bounds(y,eta)
    lp=build_relaxation(g,bounds,data)
    bags=sorted(set([tuple(range(18))]+[c.polynomial.support for c in g.equalities+g.inequalities+data
                                     if c.polynomial.support]),key=lambda b:(len(b),b))
    setup=add_moment_variables(lp,bags);closure=add_linear_constraint_products(lp,bags)
    solver=PersistentLP(lp);records=[];cut_log=[];best=F(0)
    print(json.dumps(dict(stage='built',seconds=time.monotonic()-started,lp=lp.statistics())),flush=True)
    for iteration in range(3):
        if time.monotonic()-started>30:break
        result=solver.propose_bound(objective_index,sense='lower',time_limit=4,include_witness=False)
        rec=compact_result(result);rec.update(index=objective_index,name='wedge_energy',sense='lower',
            iteration=iteration,ub_rows=len(lp.ub_rows))
        if result.get('certificate'):
            value=lp.centers[objective_index]+lp.scales[objective_index]*exact_rational(result['certificate']['exact_bound'])
            best=max(best,value);rec['exact_physical_objective_bound']=encode_rational(value)
        records.append(rec)
        print(json.dumps(dict(iteration=iteration,status=result['proposal']['status'],
            certified_energy_lower=float(best),seconds=time.monotonic()-started)),flush=True)
        if iteration==2 or not result.get('solution') or time.monotonic()-started>30:break
        cuts=separate_moment_cuts(lp,result['solution'],bags,max_cuts=48,max_bags=2000,negativity_tol=1e-7)
        if not cuts:break
        append_moment_cuts(lp,cuts)
        cut_log.append(dict(after_iteration=iteration,count=len(cuts),
            cuts=[{k:v for k,v in c.items() if k not in ('row','rhs')} for c in cuts]))
    elapsed=time.monotonic()-started
    lp_path=folder/'reduced_transfer_bounds.lp.json.gz'
    with gzip.open(lp_path,'wt',encoding='utf-8') as stream:json.dump(export_lp(lp),stream)
    sources=['risley_lattice/reduced_transfer_graph.py','risley_lattice/polynomial_lp.py',
             'risley_lattice/highs_proposals.py','risley_lattice/moment_cuts.py',
             'risley_lattice/poly_dual.py','experiments/reduced_transfer_bounds.py']
    record=dict(complete=True,planned_max_proposals=3,completed_proposals=len(records),
        numerical_seconds=elapsed,computation_budget_seconds=30,hard_wall_seconds=60,
        per_proposal_solver_limit_seconds=4,objective='sum_i tan(ax_i)^2',
        objective_index=objective_index,exact_energy_lower_bound=encode_rational(best),
        useful_positive_bound=best>0,samples=10,ideal_dt=[1,20],eta=encode_rational(eta),
        observations=saved['observations'],original_physical_unknowns=18,physical_parameters_fixed=0,
        data_source_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        analytic_excursion_cut_supplied=False,graph=g.statistics(),lp=lp.statistics(),
        moment_setup=setup,linear_closure=closure,records=records,cut_rounds=cut_log,
        lp_file=str(lp_path),lp_sha256=hashlib.sha256(lp_path.read_bytes()).hexdigest(),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        scope='Exact dual bounds under the proved reduced graph containment; no physical root or recovery',
        inverse_or_population_searches=0)
    path=folder/'reduced_transfer_bounds.json';path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(seconds=elapsed,proposals=len(records),certified_energy_lower=float(best),output=str(path))),flush=True)


if __name__=='__main__':
    watchdog=threading.Timer(60,lambda:os._exit(124));watchdog.daemon=True;watchdog.start()
    try:main()
    finally:watchdog.cancel()
