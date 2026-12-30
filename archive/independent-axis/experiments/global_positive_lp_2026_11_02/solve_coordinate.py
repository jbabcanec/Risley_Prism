"""One completed LP coordinate-strength diagnostic on the unchanged record.

No wall-clock/iteration cutoff, randomized cases, restart loop, or fitted box.
This does NOT claim global accuracy: every component and every coordinate,
plus physical existence, would be needed for that stronger conclusion.
"""
import argparse
from fractions import Fraction as F
import gzip
import hashlib
import json
from math import lcm
import os
from pathlib import Path
import sys
import time

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.global_positive_lp import prepare_global_positive_lp, lp_fingerprint
from risley_lattice.poly_dual import exact_rational, encode_rational, verify_bound


def rationalize_rows(rows,rhs,values,bits=128):
    """Proposal only: make each row-times-multiplier exactly dyadic.

    D is a common denominator of this exact row INCLUDING its RHS.
    Rounding lambda/D to a dyadic with bits+bit_length(D) places gives
    abs(lambda_new-lambda)<2**(-bits-1), and cancels all row denominators.
    Exact residual correction, not this small error, proves the final bound.
    """
    result=[]
    for row,right,value in zip(rows,rhs,values):
        value=F(float(value))
        if not value:result.append(F(0));continue
        denominator=lcm(right.denominator,*(q.denominator for q in row.values()))
        exponent=bits+denominator.bit_length()
        rounded=round(value*(1<<exponent)/denominator)
        result.append(F(denominator*rounded,1<<exponent))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--component',type=int,default=0)
    parser.add_argument('--coordinate',type=int,default=12)
    parser.add_argument('--sense',choices=('lower','upper'),default='upper')
    parser.add_argument('--minors',action='store_true')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if not 0<=args.coordinate<18:raise ValueError('Physical coordinate required')
    out=Path(args.output).resolve()
    if out.exists():raise ValueError('Refusing to overwrite an earlier receipt')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record_bytes=record_path.read_bytes();record=json.loads(record_bytes)
    start=time.monotonic()
    plan=prepare_global_positive_lp(record['positions'],eta=record['eta'])
    graph,lp,audit=plan.build_component(args.component,append_minors=args.minors)
    print(json.dumps(dict(stage='built',seconds=time.monotonic()-start,
        component=args.component,required_components=plan.component_count,lp=lp.statistics())),flush=True)
    # Use the installed SciPy HiGHS backend; no optional highspy install needed.
    import numpy as np
    from scipy.optimize import linprog
    eq_matrix,eq_rhs,ub_matrix,ub_rhs=lp.numerical_arrays()
    objective=np.zeros(len(lp.names));objective[args.coordinate]=1 if args.sense=='lower' else -1
    fit=linprog(objective,A_eq=eq_matrix,b_eq=eq_rhs,A_ub=ub_matrix,b_ub=ub_rhs,
        bounds=[(float(a),float(b)) for a,b in lp.bounds],method='highs-ipm',
        options={'disp':True,'ipm_optimality_tolerance':1e-10})
    if not fit.success:raise RuntimeError('LP did not complete optimally: '+fit.message)
    eq=rationalize_rows(lp.eq_rows,lp.eq_rhs,
        [v*(1 if args.sense=='lower' else -1) for v in fit.eqlin.marginals])
    ub=rationalize_rows(lp.ub_rows,lp.ub_rhs,[max(0.,-v) for v in fit.ineqlin.marginals])
    proof=verify_bound({args.coordinate:1},lp.eq_rows,lp.eq_rhs,lp.ub_rows,lp.ub_rhs,
                      lp.bounds,eq,ub,sense=args.sense,include_witness=False)
    solver=dict(success=True,status=int(fit.status),message=fit.message,
        numerical_objective=float(fit.fun)*(1 if args.sense=='lower' else -1),
        ipm_iterations=int(fit.nit),crossover_iterations=int(fit.crossover_nit),
        rationalization='row common-denominator cancellation to128-bit multiplier accuracy')
    bound=exact_rational(proof['exact_bound'])
    transformed=lp.centers[args.coordinate]+lp.scales[args.coordinate]*bound
    evidence=dict(audit=audit,coordinate=args.coordinate,sense=args.sense,solver=solver,
        multipliers=dict(equalities=list(map(encode_rational,eq)),inequalities=list(map(encode_rational,ub))),
        certificate=proof,normalized_primal_proposal=fit.x.tolist())
    witness_path=out.with_suffix('.dual.json.gz')
    with gzip.open(witness_path,'wt',encoding='utf-8') as stream:json.dump(evidence,stream,separators=(',',':'))
    result=dict(status='COMPLETED_COORDINATE_BOUND_ONLY',record_sha256=hashlib.sha256(record_bytes).hexdigest(),
        source_hashes=audit['source_hashes'],lp_sha256=audit['lp_sha256'],
        component_index=args.component,global_components_required=plan.component_count,
        coordinate=args.coordinate,coordinate_name=lp.names[args.coordinate],sense=args.sense,
        solver=solver,normalized_exact_bound=proof['exact_bound'],
        transformed_exact_bound=[transformed.numerator,transformed.denominator],
        transformed_display=float(transformed),
        exact_normalized_box_correction=proof['box_correction'],
        prior_transformed_interval=[float(lp.centers[args.coordinate]-lp.scales[args.coordinate]),
                                    float(lp.centers[args.coordinate]+lp.scales[args.coordinate])],
        wall_seconds=time.monotonic()-start,solver_time_cutoff=None,solver_iteration_cutoff=None,
        dual_evidence_path=str(witness_path.relative_to(ROOT)),
        dual_evidence_sha256=hashlib.sha256(witness_path.read_bytes()).hexdigest(),
        full18_positive_accuracy_proved=False,physical_existence_proved=False,
        candidate_or_truth_read=False,observations_included=200)
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','transformed_exact_bound','exact_normalized_box_correction')}),flush=True)


if __name__=='__main__':main()
