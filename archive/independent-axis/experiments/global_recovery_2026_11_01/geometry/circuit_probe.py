"""Full-prior, actual-record LP8 probe with two four-affine elimination cuts."""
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
from division_free_circuits import build_circuit_cuts, verify_circuit_cuts
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def main():
    output = Path(__file__).with_name('circuits_8.json')
    proof_path = output.with_suffix('.proof.json.gz')
    if output.exists() or proof_path.exists():
        raise FileExistsError('Preserve existing evidence')
    record_path = Path(__file__).resolve().parents[1]/'discovery/record.json'
    raw = record_path.read_bytes()
    record = json.loads(raw)
    assert record['model']=='independent_axis' and record['clock']=='ideal_k_over_20'
    started = time.monotonic()
    y = np.asarray(record['positions'][:8])
    eta = F.from_float(float(record['eta']))
    source = build_reduced_transfer_graph(8)
    source_bounds = source.tightened_bounds(y,eta)
    observations = {(axis,k):F.from_float(float(y[k,axis])) for k in range(8) for axis in (0,1)}
    circuits = (((0,0),(1,0),(0,3),(1,3),(0,7)),
                ((0,0),(1,0),(0,3),(1,3),(1,7)))
    extension = build_circuit_cuts(source,observations,eta,circuits=circuits,bounds=source_bounds)
    assert verify_circuit_cuts(source,extension)
    graph = extension['graph']
    initial = dict(graph.rational_bounds)
    network = PolynomialContractorNetwork.from_graph(graph,graph.observation_constraints(y,eta))
    propagation = network.contract(initial,max_steps=10000,max_rational_bits=1024,include_events=True)
    print(json.dumps(dict(stage='propagation',seconds=time.monotonic()-started,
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
        generation_truth_read=False,candidate_read=False,sample_indices=list(range(8)),
        subset_exclusion_safe_for_full_record=True,compatible_points_preserved=True,
        outer_survivors_not_physical_solutions=True,seconds=time.monotonic()-started,
        protocol=dict(max_steps=10000,max_rational_bits=1024,max_rounds=1,max_proposals=37,proposal_time_limit=2.),
        circuit_rows=circuits,exact_identity_checks=extension['exact_identity_checks'],
        added_variables=extension['added_variables'],added_equalities=extension['added_equalities'],
        added_inequalities=extension['added_inequalities'],
        source_fingerprint=extension['source_fingerprint'],extended_fingerprint=extension['extended_fingerprint'],
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        propagation={k:v for k,v in propagation.items() if k not in ('box','events')},
        lp=None if contraction is None else {k:v for k,v in contraction.items() if k not in ('box','events')},
        physical_coordinate_bounds=None if retained is None else [dict(name=graph.variable_names[j],
            original=initial[j],retained=retained[j],retained_width_fraction=
            (retained[j][1]-retained[j][0])/(initial[j][1]-initial[j][0])) for j in range(18)])
    sources = ('risley_lattice/reduced_transfer_graph.py','risley_lattice/polynomial_contractors.py',
        'risley_lattice/verified_lp_contractor_2026_09_27.py','risley_lattice/poly_dual.py',
        'risley_lattice/polynomial_lp.py','experiments/global_recovery_2026_11_01/geometry/division_free_circuits.py',
        'experiments/global_recovery_2026_11_01/geometry/circuit_probe.py')
    report['source_hashes'] = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    with gzip.open(proof_path,'wt',encoding='utf-8') as stream:
        json.dump(encode(dict(propagation=propagation,lp=contraction)),stream)
    report['proof_sha256'] = hashlib.sha256(proof_path.read_bytes()).hexdigest()
    with output.open('x',encoding='utf-8') as stream:
        json.dump(encode(report),stream,indent=2)
    print(json.dumps(dict(status=last['status'],seconds=report['seconds'],
        lp=None if contraction is None else {k:contraction[k] for k in
            ('termination','verified_proposal_count','bound_updates','changed_shared_indices')},
        output=str(output))),flush=True)


if __name__=='__main__':
    main()
