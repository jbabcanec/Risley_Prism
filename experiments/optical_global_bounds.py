"""One capped full-prior study with proved optical bounds and a reused LP basis."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,gzip,hashlib,time,threading
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.projective_graph import build_projective_graph
from risley_lattice.optical_bounds import tighten_optical_bounds
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.moment_cuts import add_moment_variables,add_linear_constraint_products
from risley_lattice.highs_proposals import PersistentLP
from risley_lattice.poly_dual import exact_rational,encode_rational
from experiments.projective_global_bounds import compact_result,export_lp


def main():
    started=time.monotonic();folder=ROOT/'experiments/results/algebraic_2026_09_16'
    fixture_path=folder/'graph_check.json'
    theta=next(r['theta_native'] for r in json.loads(fixture_path.read_text())['comparisons']
               if r['case']=='fixed_regular')
    graph=build_projective_graph(10)
    y=graph.output(graph.witness_from_theta(theta));eta=F(1,10**6)
    data=graph.observation_constraints(y,eta)
    initial=graph.tightened_bounds(y,eta);bounds=tighten_optical_bounds(graph,initial)
    lp=build_relaxation(graph,bounds,data)
    bags=sorted(set([tuple(range(18))]+[c.polynomial.support for c in graph.equalities+graph.inequalities+data
                                      if c.polynomial.support]),key=lambda b:(len(b),b))
    moment_setup=add_moment_variables(lp,bags);closure=add_linear_constraint_products(lp,bags)
    solver=PersistentLP(lp);records=[];intervals=[[F(-1),F(1)] for _ in range(18)]
    print(json.dumps(dict(stage='built',seconds=time.monotonic()-started,statistics=lp.statistics())),flush=True)
    for index in range(18):
        for sense in ('lower','upper'):
            if time.monotonic()-started>80:break
            result=solver.propose_bound(index,sense=sense,time_limit=2,include_witness=False)
            rec=compact_result(result);rec.update(index=index,name=graph.physical_names[index],sense=sense)
            records.append(rec)
            if rec['certificate']:
                bound=exact_rational(rec['certificate']['exact_bound'])
                if sense=='lower':intervals[index][0]=max(intervals[index][0],bound)
                else:intervals[index][1]=min(intervals[index][1],bound)
        print(f'{index:02d} {graph.physical_names[index]} width={float((intervals[index][1]-intervals[index][0])/2):.12g}',flush=True)
        if time.monotonic()-started>80:break
    runtime=time.monotonic()-started
    lp_path=folder/'optical_global_m10.lp.json.gz'
    with gzip.open(lp_path,'wt',encoding='utf-8') as out:json.dump(export_lp(lp),out)
    widths=[]
    for index,(lo,hi) in enumerate(intervals):
        widths.append(dict(index=index,name=graph.physical_names[index],
            normalized_lower=encode_rational(lo),normalized_upper=encode_rational(hi),
            fraction_of_encoded_outer_prior_width=float((hi-lo)/2),
            native_if_affine_lower=encode_rational(lp.centers[index]+lp.scales[index]*lo)
                if index in (9,10,11,12,13,16,17) else None,
            native_if_affine_upper=encode_rational(lp.centers[index]+lp.scales[index]*hi)
                if index in (9,10,11,12,13,16,17) else None))
    sources=['risley_lattice/optical_bounds.py','risley_lattice/projective_graph.py',
        'risley_lattice/polynomial_lp.py','risley_lattice/moment_cuts.py',
        'risley_lattice/highs_proposals.py','risley_lattice/poly_dual.py',
        'experiments/projective_global_bounds.py','experiments/optical_global_bounds.py']
    record=dict(complete=len(records)==36,planned_objectives=36,completed_objectives=len(records),
        samples=10,ideal_dt=[1,20],eta=encode_rational(eta),
        numerical_seconds=runtime,computation_budget_seconds=80,hard_wall_seconds=120,
        original_physical_unknowns=18,physical_parameters_fixed=0,
        positive_margins='Derived from original prior and Snell branch, not imposed restrictions',
        observations=y.tolist(),fixture_theta_for_generation_only=theta,
        physical_compatibility_proved=False,
        bounds_tightened_count=sum(bounds[i]!=initial[i] for i in bounds),
        lp=lp.statistics(),moment_setup=moment_setup,linear_closure=closure,
        coordinate_bounds=widths,records=records,lp_file=str(lp_path),
        lp_sha256=hashlib.sha256(lp_path.read_bytes()).hexdigest(),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        scope='Exact-verified LP objective bounds under analytic containment; no inverse/population run',
        solver='HiGHS persistent basis; any finite dual proposal corrected in exact rational arithmetic')
    path=folder/'optical_global_m10.json'
    path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(complete=record['complete'],objectives=len(records),seconds=runtime,
        narrowed=[r['name'] for r in widths if r['fraction_of_encoded_outer_prior_width']<1-1e-8],output=str(path))),flush=True)


if __name__=='__main__':
    watchdog=threading.Timer(120,lambda:os._exit(124));watchdog.daemon=True;watchdog.start()
    try:main()
    finally:watchdog.cancel()
