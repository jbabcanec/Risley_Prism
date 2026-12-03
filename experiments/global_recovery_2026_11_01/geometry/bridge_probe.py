"""Actual-record, full-prior comparison for exact shared-geometry cuts.

The input record selects no unknown parameter. All eighteen physical
coordinates retain their broad original outer prior. Exact polynomial
identities verify the bridge; a fitted-point evaluation is a separate
floating diagnostic and never supplies a contraction or physical proof.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from copy import deepcopy
from fractions import Fraction as F
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if '--local-deps' in sys.argv:
    sys.path.insert(0, str(ROOT/'.codex-deps'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contractor_probe import encode
import numpy as np
import scipy
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.output_geometry_bridge_2026_09_27 import (
    build_output_geometry_bridge, verify_output_geometry_bridge, _fingerprint)
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def exact_bridge_checks(source, bounds, bridge):
    """Replay all-domain identities and rank-free cones with exact rationals."""
    assert verify_output_geometry_bridge(source, bounds, bridge)
    graph = bridge['graph']
    equations = {c.label: c for c in graph.equalities}
    inequalities = {c.label: c for c in graph.inequalities}
    for identity in bridge['identities']:
        residual = equations[identity['label']].polynomial
        for parent, multiplier in identity['terms']:
            residual = residual-multiplier*equations[parent].polynomial
        assert not residual.terms
    for cone in bridge['cones']:
        v = P.variable(cone['coordinate'])
        lo, hi = cone['interval']
        d, n = cone['determinant'], cone['numerator']
        e = equations[cone['relation']].polynomial
        residual = (inequalities[cone['label']].polynomial
                    -d*d*(v-lo)*(hi-v)-e*((hi+lo-2*v)*d-e))
        assert not residual.terms
    assert graph.physical_names == source.physical_names
    assert all(graph.rational_bounds[j] == source.rational_bounds[j] for j in range(18))
    assert not bridge['requires_nonzero_determinant']
    broken = deepcopy(bridge)
    last = broken['graph'].equalities[-1]
    broken['graph'].equalities[-1] = Constraint(last.label, last.polynomial+1, last.relation)
    assert not verify_output_geometry_bridge(source, bounds, broken)
    singular = build_output_geometry_bridge(source, bounds,
        pairs=((0, 0, 1), (0, 1, 0)), pivots=((0, 1),))
    assert verify_output_geometry_bridge(source, bounds, singular)
    assert not singular['requires_nonzero_determinant']
    return dict(exact_identity_replays=len(bridge['identities']),
                exact_rank_free_cone_replays=len(bridge['cones']),
                corrupted_identity_rejected=True, singular_pivot_retained=True,
                all18_original_outer_bounds_retained=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-deps', action='store_true')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('bridge_8.json'))
    parser.add_argument('--lp', action='store_true')
    args = parser.parse_args()
    proof_path = args.output.with_suffix('.proof.json.gz')
    if args.output.exists() or proof_path.exists():
        raise FileExistsError('Preserve existing evidence')
    folder = Path(__file__).resolve().parents[1]
    record_path = folder/'discovery/record.json'
    raw = record_path.read_bytes()
    record = json.loads(raw)
    assert record['model'] == 'independent_axis' and record['clock'] == 'ideal_k_over_20'
    started = time.monotonic()
    y = np.asarray(record['positions'][:8])
    eta = F.from_float(float(record['eta']))
    source = build_reduced_transfer_graph(8)
    bounds = source.tightened_bounds(y, eta)
    source_hash = _fingerprint(source)
    pairs = ((0,0,1), (1,0,1), (0,0,3), (1,0,3),
             (0,0,7), (1,0,7), (0,3,7), (1,3,7))
    pivots = ((0,1), (2,3), (4,5), (6,7))
    bridge = build_output_geometry_bridge(source, bounds, pairs=pairs, pivots=pivots)
    assert bridge['status'] == 'ready'
    checks = exact_bridge_checks(source, bounds, bridge)
    assert _fingerprint(source) == source_hash
    graph = bridge['graph']
    data = graph.observation_constraints(y, eta)
    initial = dict(graph.rational_bounds)
    network = PolynomialContractorNetwork.from_graph(graph, data)
    propagated = network.contract(initial, max_steps=10000,
        max_rational_bits=1024, include_events=True)
    print(json.dumps(dict(stage='propagation', seconds=time.monotonic()-started,
        variables=len(graph.variable_names), status=propagated['status'],
        termination=propagated['termination'], shared=propagated['changed_shared_indices'])), flush=True)
    contraction = None
    if args.lp and propagated['status'] != 'excluded':
        lp = VerifiedLPContractor.from_network(network)
        contraction = lp.contract(propagated['box'], coordinates=tuple(range(18)),
            max_rounds=1, max_proposals=37, time_limit=2., include_events=True)
    last = contraction if contraction is not None else propagated
    retained = last['box']
    # This only checks that the blind-fit numerical evaluation has no gross
    # graph mismatch. The exact identities above carry the proof scope.
    candidate_path = folder/'discovery/candidate.json'
    candidate_raw = candidate_path.read_bytes()
    candidate = json.loads(candidate_raw)['result']['parameters']
    witness = graph.witness_from_theta(candidate)
    diagnostic = graph.evaluate(witness)
    diagnostic['source'] = 'saved observation-only fit; no generating truth read'
    summary = dict(status=last['status'], full18_recovery=False,
        full_original_prior_contained_in_outer_graph=True,
        physical_parameters_fixed=0, sample_indices=list(range(8)),
        subset_exclusion_safe_for_full_record=True,
        record_sha256=hashlib.sha256(raw).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate_raw).hexdigest(),
        candidate_used_for_contraction=False, generation_truth_read=False,
        compatible_points_preserved=True, survivors_are_not_physical_solutions=True,
        seconds=time.monotonic()-started,
        protocol=dict(max_steps=10000, max_rational_bits=1024, lp=args.lp,
                      max_rounds=1, max_proposals=37, proposal_time_limit=2.),
        bridge=dict(pairs=pairs, pivots=pivots, added_variables=bridge['added_variables'],
                    added_equalities=bridge['added_equalities'],
                    added_inequalities=bridge['added_inequalities'],
                    source_fingerprint=source_hash,
                    extended_fingerprint=bridge['extended_fingerprint']),
        exact_checks=checks, floating_candidate_diagnostic=diagnostic,
        runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
        propagation={k:v for k,v in propagated.items() if k not in ('box','events')},
        lp=None if contraction is None else {k:v for k,v in contraction.items() if k not in ('box','events')},
        physical_coordinate_bounds=None if retained is None else [
            dict(name=graph.variable_names[j], original=initial[j], retained=retained[j],
                 retained_width_fraction=(retained[j][1]-retained[j][0])/(initial[j][1]-initial[j][0]))
            for j in range(18)])
    dependencies = ('reduced_transfer_graph.py', 'output_geometry_bridge_2026_09_27.py',
                    'polynomial_contractors.py', 'verified_lp_contractor_2026_09_27.py',
                    'poly_dual.py', 'polynomial_lp.py')
    summary['source_hashes'] = {name:hashlib.sha256((ROOT/'risley_lattice'/name).read_bytes()).hexdigest()
                                for name in dependencies}
    summary['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(proof_path, 'wt', encoding='utf-8') as stream:
        json.dump(encode(dict(propagation=propagated, lp=contraction)), stream)
    summary['proof_sha256'] = hashlib.sha256(proof_path.read_bytes()).hexdigest()
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(encode(summary), stream, indent=2)
    print(json.dumps(dict(status=last['status'], seconds=summary['seconds'],
        lp=None if contraction is None else {k:contraction[k] for k in
            ('termination','verified_proposal_count','bound_updates','changed_shared_indices')},
        ranges=None if retained is None else {graph.variable_names[j]:[float(v) for v in retained[j]]
                                             for j in range(18)}, output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
