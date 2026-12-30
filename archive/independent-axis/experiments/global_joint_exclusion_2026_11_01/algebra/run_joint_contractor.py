"""Actual frozen-record propagation with new joint x/y constraints."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from joint_axis_bounds import ROOT,plain
from joint_overlay import compile_joint_overlay
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from risley_lattice.output_transmission_refinement_2026_09_27 import exit_margins_from_amplitude
from risley_lattice.dyadic_contractors import DyadicPolynomialContractorNetwork

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=160000)
    parser.add_argument('--samples',type=int,default=200)
    parser.add_argument('--normal-gap',action='store_true')
    args=parser.parse_args()
    output=HERE/f'joint_contract_{args.samples}{"_normal_gap" if args.normal_gap else ""}.json'
    if output.exists():raise FileExistsError('Preserve completed evidence')
    path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    raw=path.read_bytes();record=json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest()
    assert digest=='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    assert record['model']=='independent_axis' and record['clock']=='ideal_k_over_20'
    assert 1<=args.samples<=len(record['positions'])
    proof_path=HERE/'joint_bound_certificate.json';proof=json.loads(proof_path.read_text())
    y=np.asarray(record['positions'][:args.samples]);eta=F(record['eta'])
    graph=build_reduced_transfer_graph(args.samples)
    bounds=graph.tightened_bounds(y,eta)
    original=build_outer_margin_overlay(graph,bounds);assert original['status']=='ready'
    bounds=dict(original['bounds'])
    joint=compile_joint_overlay(graph,proof)
    for j,(lo,hi) in enumerate(joint['native_outer_bounds']):
        bounds[j]=(max(bounds[j][0],lo),min(bounds[j][1],hi))
    index={name:i for i,name in enumerate(graph.variable_names)}
    for k,row in enumerate(y):
        for axis,observation in enumerate(row):
            margins=exit_margins_from_amplitude(abs(F(observation))+eta)
            for j,key in ((1,'second_E_lower'),(2,'third_E_lower')):
                i=index[f'prism_{axis}_{k}_{j}_E']
                bounds[i]=(max(bounds[i][0],margins[key]),bounds[i][1])
    extra=tuple(graph.observation_constraints(y,eta))+tuple(original['extra_constraints'])+tuple(joint['constraints'])
    transformation=None
    if args.normal_gap:
        from normal_gap_transform import transform_normal_gaps
        transformation=transform_normal_gaps(graph,bounds,extra)
        network=DyadicPolynomialContractorNetwork(transformation['variable_names'],
            transformation['constraints'],shared_indices=range(18))
        bounds=transformation['bounds']
    else:
        network=DyadicPolynomialContractorNetwork.from_graph(graph,extra)
    initial=[bounds[j] for j in range(18)]
    start=time.monotonic()
    result=network.contract(bounds,max_steps=args.steps,dyadic_bits=80,sqrt_bits=96)
    seconds=time.monotonic()-start
    # Positive regional control uses the same replayed joint root inequality.
    gamma=F(proof['certificate']['second_normalized_exit_root_squared_sum_lower'])
    ex,ey,a=(P.variable(i) for i in range(3))
    cut=Constraint('replayed_second_exit_pair',ex*ex+ey*ey-gamma*(1+a*a),'ge')
    small=DyadicPolynomialContractorNetwork(('Ex','Ey','a'),[cut],shared_indices=range(3))
    excluded=small.contract(((0,F(1,20)),(0,F(1,20)),joint['native_outer_bounds'][4]),max_steps=20)
    retained=small.contract(((0,0),(F(1,10),F(1,10)),joint['native_outer_bounds'][4]),max_steps=20)
    assert excluded['status']=='excluded' and retained['status']=='unresolved'
    physical=[]
    if result['box'] is not None:
        physical=[dict(index=j,name=graph.variable_names[j],before=initial[j],after=result['box'][j])
                  for j in range(18) if result['box'][j]!=initial[j]]
    report=dict(record_sha256=digest,proof_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        exact_eta=str(eta),sample_indices=list(range(args.samples)),
        binding=joint['binding'],normal_gap_transformation=None if transformation is None else transformation['binding'],
        status=result['status'],seconds=seconds,
        result=result,physical_parameter_bound_updates=physical,
        simultaneous_near_critical_region_control=excluded,
        one_zero_exit_root_retention_control=retained,
        candidate_read=False,truth_read=False,full_original_prior=True,
        broader_coarse_outer_prior_not_claimed=True,global_recovery_proved=False,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.write_text(json.dumps(plain(report),indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],termination=result['termination'],seconds=seconds,
        constraint_visits=result['constraint_visits'],bound_updates=result['bound_updates'],
        physical_parameter_bound_updates=len(physical),near_critical_region=excluded['status'],
        one_zero_root=retained['status'])),flush=True)


if __name__=='__main__':main()
