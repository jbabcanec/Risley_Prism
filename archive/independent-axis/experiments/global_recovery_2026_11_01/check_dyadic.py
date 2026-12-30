"""Exact containment controls and actual optical dyadic propagation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.dyadic_contractors import OutwardDyadicOps,DyadicPolynomialContractorNetwork
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from risley_lattice.output_transmission_refinement_2026_09_27 import exit_margins_from_amplitude
from contractor_probe import encode
HERE=Path(__file__).resolve().parent


def controls():
    rng=random.Random(20261101)
    ops=OutwardDyadicOps(12)
    primitives=0
    for _ in range(300):
        a=sorted(F(rng.randint(-100,100),rng.randint(1,29)) for j in range(2))
        b=sorted(F(rng.randint(-100,100),rng.randint(1,29)) for j in range(2))
        for result,values in ((ops.add(a,b),[x+y for x in a for y in b]),
                              (ops.mul(a,b),[x*y for x in a for y in b]),
                              (ops.square(a),[x*x for x in a]+([F(0)] if a[0]<=0<=a[1] else []))):
            assert result[0]<=min(values)<=max(values)<=result[1]
            primitives+=1
        result=ops.div(a,b)
        if b[0]<=0<=b[1]:assert result is None
        else:
            values=[x/y for x in a for y in b]
            assert result[0]<=min(values)<=max(values)<=result[1]
            primitives+=1
    retained=0
    for _ in range(36):
        truth=[F(rng.randint(-8,8),7) for j in range(3)]
        rows=[]
        for j,relation in enumerate(('eq','eq','ge','gt','ne')):
            terms={}
            for m in [(0,),(1,),(2,),(0,0),(0,1),(1,2),(2,2)]:
                terms[m]=F(rng.randint(-5,5),rng.randint(1,13))
            at=sum(c*__import__('math').prod(truth[i] for i in m) for m,c in terms.items())
            terms[()]=-at+(F(0) if relation=='eq' else F(1,7))
            rows.append(Constraint(str(j),P(terms),relation))
        net=DyadicPolynomialContractorNetwork(('x','y','z'),rows,shared_indices=(0,1,2))
        result=net.contract([(-F(2),F(2))]*3,max_steps=400,dyadic_bits=16)
        assert result['status']=='unresolved'
        assert all(lo<=x<=hi for x,(lo,hi) in zip(truth,result['box']))
        retained+=1
    x=P.variable(0)
    net=DyadicPolynomialContractorNetwork(('x',),[Constraint('impossible',x*x+1,'eq')],shared_indices=(0,))
    assert net.contract([(-F(2),F(2))])['status']=='excluded'
    assert net.cid([(-F(2),F(2))],0,max_total_steps=0)['termination']=='resource_limit'
    return dict(all_passed=True,exact_primitive_containment_checks=primitives,
                compatible_quadratic_systems_retained=retained,strict_guards_and_zero_budget_passed=True)


def optical(n,steps,native_prior=False):
    path=HERE/'discovery/record.json'
    record=json.loads(path.read_bytes())
    y=np.asarray(record['positions'][:n],dtype=float); eta=F(record['eta'])
    graph=build_reduced_transfer_graph(n)
    bounds=graph.tightened_bounds(y,eta)
    overlay=build_outer_margin_overlay(graph,bounds)
    assert overlay['status']=='ready'
    # This overlay contains the complete original physical prior. The
    # following additional bounds follow from actual output bands.
    bounds=dict(enumerate(overlay['bounds'])) if not isinstance(overlay['bounds'],dict) else dict(overlay['bounds'])
    if native_prior:
        from risley_lattice.exterior_relaxation import rational_prior_bounds
        for i,(lo,hi) in enumerate(rational_prior_bounds(80)):
            bounds[i]=(max(bounds[i][0],lo),min(bounds[i][1],hi))
    index={name:i for i,name in enumerate(graph.variable_names)}
    for k,row in enumerate(y):
        for axis,value in enumerate(row):
            margins=exit_margins_from_amplitude(abs(F(value))+eta)
            for j,key in ((1,'second_E_lower'),(2,'third_E_lower')):
                i=index[f'prism_{axis}_{k}_{j}_E']; lo,hi=bounds[i]
                bounds[i]=(max(lo,margins[key]),hi)
    network=DyadicPolynomialContractorNetwork.from_graph(graph,
        tuple(graph.observation_constraints(y,eta))+tuple(overlay['extra_constraints']))
    physical_initial=[bounds[i] for i in range(18)]
    started=time.monotonic()
    result=network.contract(bounds,max_steps=steps,dyadic_bits=80,sqrt_bits=96)
    return dict(record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),truth_file_read=False,
        full_original_prior=True,all18_parameters_unknown=True,sample_indices=list(range(n)),
        status=result['status'],global_recovery_proved=False,seconds=time.monotonic()-started,
        native_prior_rounded_outward=native_prior,
        graph_constraints=len(network.constraints),result=result,
        physical_bounds=None if result['box'] is None else [dict(name=graph.variable_names[j],
            original=physical_initial[j],retained=result['box'][j]) for j in range(18)])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--samples',type=int)
    ap.add_argument('--steps',type=int,default=80000)
    ap.add_argument('--native-prior',action='store_true')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError('Preserve evidence')
    result=controls() if args.samples is None else optical(args.samples,args.steps,args.native_prior)
    result['dyadic_source_sha256']=hashlib.sha256((ROOT/'risley_lattice/dyadic_contractors.py').read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:json.dump(encode(result),f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('result','physical_bounds','sample_indices')},default=str),flush=True)
    if 'result' in result:
        print(json.dumps({k:result['result'][k] for k in ('status','termination','constraint_visits','pending_constraint_count','bound_updates','changed_shared_indices','outward_rounding_operations')}),flush=True)


if __name__=='__main__':main()
