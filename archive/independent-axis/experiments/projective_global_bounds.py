"""Predeclared, capped full-prior outer bounds; no recovery/population search."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import sys,time,json,hashlib,gzip,threading,argparse
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.projective_graph import build_projective_graph
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.poly_dual import encode_rational,exact_rational,verify_bound


def compact_result(result):
    result={k:v for k,v in result.items() if k!='solution'}
    if result.get('certificate'):
        result['certificate']={k:v for k,v in result['certificate'].items()
                               if k not in ('residual','box_support_point','witness')}
    return result


def export_lp(lp):
    def row(r):return [[int(i),encode_rational(v)] for i,v in sorted(r.items())]
    return dict(schema='risley.quadratic_outer_lp.v1',names=lp.names,
                bounds=[[encode_rational(a),encode_rational(b)] for a,b in lp.bounds],
                eq_rows=[row(r) for r in lp.eq_rows],eq_rhs=list(map(encode_rational,lp.eq_rhs)),
                ub_rows=[row(r) for r in lp.ub_rows],ub_rhs=list(map(encode_rational,lp.ub_rhs)),
                centers=list(map(encode_rational,lp.centers)),scales=list(map(encode_rational,lp.scales)),
                products=[[i,j,k] for (i,j),k in lp.products.items()])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--samples',type=int,default=10)
    parser.add_argument('--cut-rounds',type=int,default=3)
    args=parser.parse_args()
    if args.samples not in (4,10) or not 0<=args.cut_rounds<=3:
        raise ValueError('Only the predeclared small sample/round budgets are allowed')
    start=time.monotonic();folder=ROOT/'experiments/results/algebraic_2026_09_16'
    prefix=f'projective_global_m{args.samples}'
    # This fixture generates observations only. The relaxation receives no true
    # coordinate, local box, initialization, ordering proposal, or calibration.
    fixture_source=folder/'graph_check.json'
    saved=json.loads(fixture_source.read_text())
    theta=np.array(next(row['theta_native'] for row in saved['comparisons'] if row['case']=='fixed_regular'))
    graph=build_projective_graph(args.samples)
    numerical_witness=graph.witness_from_theta(theta)
    y=graph.output(numerical_witness);eta=F(1,10**6)
    observations=graph.observation_constraints(y,eta)
    bounds=graph.tightened_bounds(y,eta)
    lp=build_relaxation(graph,bounds,observations)
    bags=[tuple(range(18))]
    bags.extend(c.polynomial.support for c in graph.equalities+graph.inequalities+observations
                if c.polynomial.support)
    bags=sorted(set(bags),key=lambda b:(len(b),b))
    from risley_lattice.moment_cuts import (add_moment_variables,add_linear_constraint_products,
                                          separate_moment_cuts,append_moment_cuts)
    moment_setup=add_moment_variables(lp,bags)
    closure=add_linear_constraint_products(lp,bags)
    base_ub=len(lp.ub_rows)
    print(json.dumps(dict(stage='built',seconds=time.monotonic()-start,lp=lp.statistics())),flush=True)
    records=[];coordinate_bounds=[]
    for i in range(18):
        interval=[F(-1),F(1)];pair=[]
        for sense in ('lower','upper'):
            if time.monotonic()-start>120:
                raise TimeoutError('Declared 120-second computation budget exhausted')
            result=lp.propose_bound(i,sense=sense,time_limit=2,include_witness=False)
            record=compact_result(result);record.update(index=i,name=graph.physical_names[i],sense=sense,
                                                       phase='baseline',ub_rows=len(lp.ub_rows))
            records.append(record);pair.append(record)
            if result['certificate']:
                v=exact_rational(result['certificate']['exact_bound'])
                interval[0 if sense=='lower' else 1]=(max(interval[0],v) if sense=='lower' else min(interval[1],v))
        lo=lp.centers[i]+lp.scales[i]*interval[0];hi=lp.centers[i]+lp.scales[i]*interval[1]
        width=(interval[1]-interval[0])/2
        coordinate_bounds.append(dict(index=i,name=graph.physical_names[i],
            transformed_lower=encode_rational(lo),transformed_upper=encode_rational(hi),
            fraction_of_encoded_outer_prior_width=float(width),
            exact_width_fraction=encode_rational(width)))
        print(f'{i:02d} {graph.physical_names[i]} certified width fraction={float(width):.12g}',flush=True)
    cut_log=[]
    # Fixed objective and three rounds, not chosen retrospectively from truth.
    for iteration in range(args.cut_rounds):
        if time.monotonic()-start>120:break
        result=lp.propose_bound(0,sense='upper',time_limit=3,include_witness=False)
        record=compact_result(result);record.update(index=0,name='h1',sense='upper',
                                                   phase='moment_cuts',iteration=iteration,ub_rows=len(lp.ub_rows))
        records.append(record)
        if not result.get('solution'):break
        cuts=separate_moment_cuts(lp,result['solution'],bags,max_cuts=48,negativity_tol=1e-7)
        if not cuts:break
        append_moment_cuts(lp,cuts)
        cut_log.append(dict(iteration=iteration,count=len(cuts),
            cuts=[{k:v for k,v in cut.items() if k not in ('row','rhs')} for cut in cuts]))
        print(f'cut round {iteration}: {len(cuts)} exact rank-one PSD cuts',flush=True)
    if cut_log and time.monotonic()-start<120:
        result=lp.propose_bound(0,sense='upper',time_limit=3,include_witness=False)
        record=compact_result(result);record.update(index=0,name='h1',sense='upper',
                                                   phase='moment_cuts_final',ub_rows=len(lp.ub_rows))
        records.append(record)
    numerical_seconds=time.monotonic()-start
    lp_file=folder/(prefix+'.lp.json.gz')
    with gzip.open(lp_file,'wt',encoding='utf-8') as stream:json.dump(export_lp(lp),stream)
    sources=['risley_lattice/projective_graph.py','risley_lattice/algebraic_graph.py',
             'risley_lattice/polynomial_lp.py','risley_lattice/poly_dual.py',
             'risley_lattice/moment_cuts.py','experiments/projective_global_bounds.py']
    report=dict(complete=True,samples=args.samples,ideal_dt=[1,20],eta=encode_rational(eta),
        numerical_seconds=numerical_seconds,hard_wall_seconds=150,computation_budget_seconds=120,
        truth_fixture_for_generation_only=theta.tolist(),observations=y.tolist(),
        fixture_source_sha256=hashlib.sha256(fixture_source.read_bytes()).hexdigest(),
        compatibility='Floating physical witness only; exact physical compatibility not proved',
        full18_unknown=True,full_original_prior_contained=True,no_positive_grazing_margin_imposed=True,
        angular_prior='Rational outer bounds contain exact transformed original angular box',
        graph=graph.statistics(),lp=lp.statistics(),moment_setup=moment_setup,linear_closure=closure,
        base_ub_rows=base_ub,coordinate_bounds=coordinate_bounds,cut_rounds=cut_log,records=records,
        lp_file=str(lp_file),lp_sha256=hashlib.sha256(lp_file.read_bytes()).hexdigest(),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        scope='Certified coordinate bounds for compact polynomial outer set; not recovery, uniqueness, or finite physical existence',
        inverse_or_population_searches=0)
    (folder/(prefix+'.json')).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=True,numerical_seconds=numerical_seconds,
        improved_coordinates=[r['name'] for r in coordinate_bounds if r['fraction_of_encoded_outer_prior_width']<1-1e-8],
        report=str(folder/(prefix+'.json')))),flush=True)


if __name__=='__main__':
    watchdog=threading.Timer(150,lambda:os._exit(124));watchdog.daemon=True;watchdog.start()
    try:main()
    finally:watchdog.cancel()
