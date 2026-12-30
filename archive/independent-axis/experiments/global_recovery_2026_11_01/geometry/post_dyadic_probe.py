"""Verified LP bounds after saved complete dyadic propagation, eight samples."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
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
from risley_lattice.output_transmission_refinement_2026_09_27 import exit_margins_from_amplitude
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def main():
    folder = Path(__file__).resolve().parents[1]
    output = Path(__file__).with_name('post_dyadic_8.json')
    proof_path = output.with_suffix('.proof.json.gz')
    if output.exists() or proof_path.exists():
        raise FileExistsError('Preserve existing evidence')
    record_path = folder/'discovery/record.json'
    prior_path = folder/'contractor/dyadic_margins_8.json'
    raw, prior_raw = record_path.read_bytes(), prior_path.read_bytes()
    record, prior = json.loads(raw), json.loads(prior_raw)
    assert record['model']=='independent_axis' and record['clock']=='ideal_k_over_20'
    assert prior['record_sha256'] == hashlib.sha256(raw).hexdigest()
    assert prior['sample_indices'] == list(range(8))
    assert prior['result']['termination']=='fixed_point'
    assert prior['result']['status']=='unresolved'
    assert prior['dyadic_source_sha256'] == hashlib.sha256((ROOT/'risley_lattice/dyadic_contractors.py').read_bytes()).hexdigest()
    sources = ('risley_lattice/reduced_transfer_graph.py','risley_lattice/dyadic_contractors.py',
        'risley_lattice/polynomial_contractors.py','risley_lattice/verified_lp_contractor_2026_09_27.py',
        'risley_lattice/poly_dual.py','risley_lattice/polynomial_lp.py',
        'risley_lattice/optical_margin_sharpening_2026_09_27.py',
        'risley_lattice/output_transmission_refinement_2026_09_27.py',
        'experiments/global_recovery_2026_11_01/check_dyadic.py',
        'experiments/global_recovery_2026_11_01/geometry/post_dyadic_probe.py')
    source_hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    start = time.monotonic()
    y = np.asarray(record['positions'][:8])
    eta = F(record['eta'])
    graph = build_reduced_transfer_graph(8)
    original = graph.tightened_bounds(y,eta)
    overlay = build_outer_margin_overlay(graph,original)
    assert overlay['status']=='ready'
    strengthened = dict(overlay['bounds'])
    index = {name:j for j,name in enumerate(graph.variable_names)}
    for k,row in enumerate(y):
        for axis,value in enumerate(row):
            margins = exit_margins_from_amplitude(abs(F(value))+eta)
            for j,key in ((1,'second_E_lower'),(2,'third_E_lower')):
                coordinate = index[f'prism_{axis}_{k}_{j}_E']
                lo,hi = strengthened[coordinate]
                strengthened[coordinate] = (max(lo,margins[key]),hi)
    exact = lambda value:F(int(value['numerator']),int(value['denominator']))
    box = tuple(tuple(exact(v) for v in pair) for pair in prior['result']['box'])
    assert len(box)==len(graph.variable_names)
    assert all(strengthened[j][0] <= lo <= hi <= strengthened[j][1]
               for j,(lo,hi) in enumerate(box))
    assert all(box[j]==original[j] for j in range(18))
    network = PolynomialContractorNetwork.from_graph(graph,
        tuple(graph.observation_constraints(y,eta))+tuple(overlay['extra_constraints']))
    assert len(network.constraints)==prior['graph_constraints']
    print(json.dumps(dict(stage='lp_start',input='saved_dyadic_fixed_point',variables=len(box),
        prior_constraint_visits=prior['result']['constraint_visits'],
        prior_bound_updates=prior['result']['bound_updates'])),flush=True)
    lp = VerifiedLPContractor.from_network(network)
    result = lp.contract(box,coordinates=tuple(range(18)),max_rounds=1,
        max_proposals=37,time_limit=2.,include_events=True)
    retained = result['box']
    stable = all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
                 for name,digest in source_hashes.items())
    assert stable
    report = dict(status=result['status'],full18_recovery=False,physical_parameters_fixed=0,
        full_original_prior_contained_in_outer_graph=True,record_sha256=hashlib.sha256(raw).hexdigest(),
        dyadic_evidence_path=str(prior_path.relative_to(ROOT)),
        dyadic_evidence_sha256=hashlib.sha256(prior_raw).hexdigest(),
        input_box_source='saved complete dyadic propagation; exact rational endpoints decoded',
        input_subset_of_rebuilt_strengthened_box=True,sample_indices=list(range(8)),
        candidate_read=False,generation_truth_read=False,compatible_points_preserved=True,
        outer_survivors_not_physical_solutions=True,seconds=time.monotonic()-start,
        protocol=dict(max_rounds=1,max_proposals=37,proposal_time_limit=2.,coordinates=list(range(18))),
        prior_propagation={k:prior['result'][k] for k in
            ('termination','constraint_visits','bound_updates','changed_shared_indices','dyadic_bits')},
        lp={k:v for k,v in result.items() if k not in ('box','events')},
        physical_coordinate_bounds=None if retained is None else [dict(name=graph.variable_names[j],
            input=box[j],retained=retained[j],retained_width_fraction=
            (retained[j][1]-retained[j][0])/(box[j][1]-box[j][0])) for j in range(18)],
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        source_hashes=source_hashes,source_hashes_unchanged_during_execution=stable,
        full200_lp_launched=False)
    with gzip.open(proof_path,'wt',encoding='utf-8') as stream:
        json.dump(encode(dict(input_box=box,lp=result)),stream)
    report['proof_sha256'] = hashlib.sha256(proof_path.read_bytes()).hexdigest()
    with output.open('x',encoding='utf-8') as stream:
        json.dump(encode(report),stream,indent=2)
    print(json.dumps(dict(status=result['status'],seconds=report['seconds'],
        lp={k:result[k] for k in ('termination','verified_proposal_count','bound_updates','changed_shared_indices')},
        output=str(output))),flush=True)


if __name__=='__main__':
    main()
