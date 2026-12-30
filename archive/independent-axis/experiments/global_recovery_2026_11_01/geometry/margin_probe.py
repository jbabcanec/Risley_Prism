"""Prior-sharpened optical graph and actual-record transmission margins.

All eighteen physical unknowns retain the full original prior. The stronger
auxiliary bounds follow from prior-wide inequalities and |F|<=|observed|+eta.
No candidate or generating parameter is read. Survivors remain unresolved.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from fractions import Fraction as F
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contractor_probe import encode
import numpy as np
import scipy
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from risley_lattice.output_transmission_margins_2026_09_27 import exit_margins_from_amplitude
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def prepare(record, samples):
    if record['model']!='independent_axis' or record['clock']!='ideal_k_over_20':
        raise ValueError('Unexpected model or sample clock')
    if type(samples) is not int or not 1 <= samples <= len(record['positions']):
        raise ValueError('Invalid sample prefix')
    y = np.asarray(record['positions'][:samples])
    eta = F.from_float(float(record['eta']))
    graph = build_reduced_transfer_graph(samples)
    initial = graph.tightened_bounds(y,eta)
    overlay = build_outer_margin_overlay(graph,initial)
    assert overlay['status']=='ready'
    bounds = dict(overlay['bounds'])
    index = {name:j for j,name in enumerate(graph.variable_names)}
    ports = []
    for k in range(samples):
        for axis in (0,1):
            observed = F.from_float(float(y[k,axis]))
            radius = abs(observed)+eta
            margins = exit_margins_from_amplitude(radius)
            for prism,key in ((1,'second_E_lower'),(2,'third_E_lower')):
                name = f'prism_{axis}_{k}_{prism}_E'
                j = index[name]
                lo,hi = bounds[j]
                lower = margins[key]
                bounds[j] = (max(lo,lower),hi)
                assert bounds[j][0] <= hi
                ports.append(dict(axis=axis,sample=k,root=name,observation=observed,
                    allowance=eta,output_abs_upper=radius,derived_lower=lower,
                    before=(lo,hi),after=bounds[j]))
    assert all(bounds[j] == initial[j] for j in range(18))
    extras = tuple(graph.observation_constraints(y,eta))+overlay['extra_constraints']
    return graph,initial,bounds,extras,overlay,ports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples',type=int,required=True)
    args = parser.parse_args()
    output = Path(__file__).with_name(f'margins_{args.samples}.json')
    proof_path = output.with_suffix('.proof.json.gz')
    if output.exists() or proof_path.exists():
        raise FileExistsError('Preserve existing evidence')
    record_path = Path(__file__).resolve().parents[1]/'discovery/record.json'
    raw = record_path.read_bytes()
    record = json.loads(raw)
    started = time.monotonic()
    graph,initial,strengthened,extras,overlay,ports = prepare(record,args.samples)
    network = PolynomialContractorNetwork.from_graph(graph,extras)
    propagation = network.contract(strengthened,max_steps=10000,max_rational_bits=1024,include_events=True)
    print(json.dumps(dict(stage='propagation',samples=args.samples,seconds=time.monotonic()-started,
        variables=len(graph.variable_names),status=propagation['status'],
        termination=propagation['termination'],shared=propagation['changed_shared_indices'])),flush=True)
    contraction = None
    if propagation['status']!='excluded':
        lp = VerifiedLPContractor.from_network(network)
        contraction = lp.contract(propagation['box'],coordinates=tuple(range(18)),
            max_rounds=1,max_proposals=37,time_limit=2.,include_events=True)
    last = contraction if contraction is not None else propagation
    retained = last['box']
    report = dict(status=last['status'],full18_recovery=False,physical_parameters_fixed=0,
        full_original_prior_contained_in_outer_graph=True,
        record_sha256=hashlib.sha256(raw).hexdigest(),only_input_file=str(record_path.relative_to(ROOT)),
        generation_truth_read=False,candidate_read=False,sample_indices=list(range(args.samples)),
        subset_exclusion_safe_for_full_record=True,compatible_points_preserved=True,
        outer_survivors_not_physical_solutions=True,seconds=time.monotonic()-started,
        protocol=dict(max_steps=10000,max_rational_bits=1024,max_rounds=1,max_proposals=37,proposal_time_limit=2.),
        strengthening=dict(prior_overlay_constraints=len(overlay['extra_constraints']),
            auxiliary_bounds_strengthened=sum(strengthened[j]!=initial[j] for j in initial),
            positive_observation_root_bounds=sum(p['derived_lower']>0 for p in ports),
            observation_root_ports=ports,native_angle_caps_applied_to_outer_graph=False,
            physical_coordinates_unchanged_before_contraction=True),
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        propagation={k:v for k,v in propagation.items() if k not in ('box','events')},
        lp=None if contraction is None else {k:v for k,v in contraction.items() if k not in ('box','events')},
        physical_coordinate_bounds=None if retained is None else [dict(name=graph.variable_names[j],
            original=initial[j],retained=retained[j],retained_width_fraction=
            (retained[j][1]-retained[j][0])/(initial[j][1]-initial[j][0])) for j in range(18)])
    sources = ('risley_lattice/reduced_transfer_graph.py','risley_lattice/polynomial_contractors.py',
        'risley_lattice/verified_lp_contractor_2026_09_27.py','risley_lattice/poly_dual.py',
        'risley_lattice/polynomial_lp.py','risley_lattice/optical_margin_sharpening_2026_09_27.py',
        'risley_lattice/output_transmission_margins_2026_09_27.py',
        'experiments/global_recovery_2026_11_01/geometry/margin_probe.py')
    report['source_hashes'] = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    with gzip.open(proof_path,'wt',encoding='utf-8') as stream:
        json.dump(encode(dict(strengthened_bounds=strengthened,propagation=propagation,lp=contraction)),stream)
    report['proof_sha256'] = hashlib.sha256(proof_path.read_bytes()).hexdigest()
    with output.open('x',encoding='utf-8') as stream:
        json.dump(encode(report),stream,indent=2)
    print(json.dumps(dict(samples=args.samples,status=last['status'],seconds=report['seconds'],
        lp=None if contraction is None else {k:contraction[k] for k in
            ('termination','verified_proposal_count','bound_updates','changed_shared_indices')},
        ranges=None if retained is None else {graph.variable_names[j]:[float(v) for v in retained[j]]
                                             for j in range(18)},output=str(output))),flush=True)


if __name__=='__main__':
    main()
