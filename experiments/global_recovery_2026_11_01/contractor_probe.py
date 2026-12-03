"""Execute shared full-prior optical propagation; no generating truth input.

The reduced graph is a closed rational outer model. Certified contraction
preserves every physical compatible system. Survivors are never solutions.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from fractions import Fraction as F
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
if '--local-deps' in sys.argv:
    sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
import scipy
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def encode(v):
    if isinstance(v,F):return {'numerator':str(v.numerator),'denominator':str(v.denominator)}
    if isinstance(v,dict):return {str(k):encode(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [encode(x) for x in v]
    if isinstance(v,np.generic):return v.item()
    return v


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--samples',type=int,default=8)
    ap.add_argument('--record',type=Path,default=Path(__file__).parent/'discovery/record.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--local-deps',action='store_true')
    ap.add_argument('--steps',type=int,default=10000)
    ap.add_argument('--lp',action='store_true')
    ap.add_argument('--rounds',type=int,default=1)
    ap.add_argument('--coordinates',default=','.join(map(str,range(18))))
    ap.add_argument('--compact-proof',action='store_true')
    args=ap.parse_args()
    coordinates=tuple(int(x) for x in args.coordinates.split(','))
    if not coordinates or any(x not in range(18) for x in coordinates) or len(set(coordinates))!=len(coordinates):
        raise ValueError('Distinct physical-coordinate indices required')
    if args.output.exists() or args.output.with_suffix('.proof.json.gz').exists():
        raise FileExistsError('Preserve existing evidence')
    raw=args.record.read_bytes(); record=json.loads(raw)
    assert record['model']=='independent_axis' and record['clock']=='ideal_k_over_20'
    assert 1<=args.samples<=len(record['positions'])
    started=time.monotonic()
    y=np.asarray(record['positions'][:args.samples]); eta=F.from_float(float(record['eta']))
    graph=build_reduced_transfer_graph(args.samples)
    data=graph.observation_constraints(y,eta)
    initial=graph.tightened_bounds(y,eta)
    network=PolynomialContractorNetwork.from_graph(graph,data)
    propagated=network.contract(initial,max_steps=args.steps,max_rational_bits=1024,
                                include_events=not args.compact_proof)
    print(json.dumps(dict(stage='propagation',seconds=time.monotonic()-started,
        variables=len(graph.variable_names),status=propagated['status'],
        termination=propagated['termination'],shared=propagated['changed_shared_indices'])),flush=True)
    contraction=None
    if args.lp and propagated['status']!='excluded':
        lp=VerifiedLPContractor.from_network(network)
        contraction=lp.contract(propagated['box'],coordinates=coordinates,
            max_rounds=args.rounds,max_proposals=(1+2*len(coordinates))*args.rounds,
            time_limit=2.,include_events=not args.compact_proof)
    last=contraction if contraction is not None else propagated
    bounds=last['box']
    summary=dict(status=last['status'],full18_recovery=False,full_original_prior=True,
        input_record_sha256=hashlib.sha256(raw).hexdigest(),
        requested_bound_coordinates=coordinates,proof_events_retained=not args.compact_proof,
        sample_indices=list(range(args.samples)),subset_exclusion_safe_for_full_record=True,
        compatible_points_preserved=True,outer_graph_survivors_not_physical_solutions=True,
        seconds=time.monotonic()-started,statistics=graph.statistics(),
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        propagation={k:v for k,v in propagated.items() if k not in ('box','events')},
        lp=None if contraction is None else {k:v for k,v in contraction.items() if k not in ('box','events')},
        physical_coordinate_bounds=None if bounds is None else [dict(name=graph.variable_names[j],
            original=initial[j],retained=bounds[j],retained_width_fraction=(bounds[j][1]-bounds[j][0])/(initial[j][1]-initial[j][0])) for j in range(18)])
    dependencies=['reduced_transfer_graph.py','polynomial_contractors.py',
        'verified_lp_contractor_2026_09_27.py','poly_dual.py','polynomial_lp.py']
    summary['source_hashes']={name:hashlib.sha256((ROOT/'risley_lattice'/name).read_bytes()).hexdigest() for name in dependencies}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    proof=args.output.with_suffix('.proof.json.gz')
    with gzip.open(proof,'wt',encoding='utf-8') as f:json.dump(encode(dict(propagation=propagated,lp=contraction)),f)
    summary['proof_sha256']=hashlib.sha256(proof.read_bytes()).hexdigest()
    with args.output.open('x',encoding='utf-8') as f:json.dump(encode(summary),f,indent=2)
    print(json.dumps(dict(status=last['status'],seconds=summary['seconds'],
        lp=None if contraction is None else {k:contraction[k] for k in ('termination','verified_proposal_count','bound_updates','changed_shared_indices')},
        ranges=None if bounds is None else {graph.variable_names[j]:[float(v) for v in bounds[j]] for j in range(18)},output=str(args.output))),flush=True)


if __name__=='__main__':main()
