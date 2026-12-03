"""Exact circuit checker controls and binding to the frozen observed record."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
if '--local-deps' in sys.argv:
    sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from division_free_circuits import build_circuit_cuts, verify_circuit_cuts, determinant
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph


def main():
    output = Path(__file__).with_name('circuit_checks.json')
    if output.exists():
        raise FileExistsError('Preserve existing evidence')
    start = time.monotonic()
    a = ((1,0,1,0),(0,1,0,1),(1,1,2,0),(2,-1,0,1),(3,2,1,1))
    matrix = tuple(tuple(P.constant(v) for v in row) for row in a)
    lam = tuple(((-1)**i*determinant(tuple(matrix[j] for j in range(5) if j != i))).terms.get((),F(0))
                for i in range(5))
    assert any(lam)
    assert all(sum(lam[i]*a[i][j] for i in range(5)) == 0 for j in range(4))
    eta = F(1,10**8)
    z = (F(51), F(13,2), F(-4), F(3))
    beta = (F(2),F(-1),F(7),F(0),F(-3))
    centers = tuple(beta[i]+sum(a[i][j]*z[j] for j in range(4)) for i in range(5))
    limit = eta*sum(map(abs,lam))
    for signs in product((-1,1),repeat=5):
        observed = tuple(v+eta*s for v,s in zip(centers,signs))
        assert abs(sum(l*(y-b) for l,y,b in zip(lam,observed,beta))) <= limit
    index = next(i for i,v in enumerate(lam) if v)
    incompatible = list(centers)
    incompatible[index] += (limit+1)/abs(lam[index])
    assert abs(sum(l*(y-b) for l,y,b in zip(lam,incompatible,beta))) > limit

    record_path = Path(__file__).resolve().parents[1]/'discovery/record.json'
    raw = record_path.read_bytes()
    record = json.loads(raw)
    assert record['clock']=='ideal_k_over_20' and record['model']=='independent_axis'
    source = build_reduced_transfer_graph(8)
    allowance = F.from_float(float(record['eta']))
    observations = {(axis,k):F.from_float(float(record['positions'][k][axis]))
                    for k in range(8) for axis in (0,1)}
    bounds = source.tightened_bounds(np.asarray(record['positions'][:8]),allowance)
    circuits = (((0,0),(1,0),(0,3),(1,3),(0,7)),
                ((0,0),(1,0),(0,3),(1,3),(1,7)))
    proof = build_circuit_cuts(source,observations,allowance,circuits=circuits,bounds=bounds)
    assert verify_circuit_cuts(source,proof)
    broken = deepcopy(proof)
    old = broken['graph'].inequalities[-1]
    broken['graph'].inequalities[-1] = Constraint(old.label,-old.polynomial,old.relation)
    assert not verify_circuit_cuts(source,broken)
    singular = build_circuit_cuts(source,observations,allowance,
        circuits=(((0,0),(0,1),(0,2),(0,3),(0,4)),),bounds=bounds)
    assert verify_circuit_cuts(source,singular)
    assert singular['exact_identity_checks'][0]['identically_zero_cofactors']==5
    report = dict(status='PASS', seconds=time.monotonic()-start,
        record_sha256=hashlib.sha256(raw).hexdigest(),
        record_path=str(record_path.relative_to(ROOT)), generation_truth_read=False,
        sample_indices=list(range(8)), exact_rational_noise_corners_checked=32,
        impossible_affine_control_excluded=True,
        rank_degenerate_circuit_retained=True, corrupted_cut_rejected=True,
        source_fingerprint=proof['source_fingerprint'],
        extended_fingerprint=proof['extended_fingerprint'],
        circuit_rows=circuits, exact_identity_checks=proof['exact_identity_checks'],
        added_variables=proof['added_variables'], added_equalities=proof['added_equalities'],
        added_inequalities=proof['added_inequalities'],
        actual_record_contractor_run=False, physical_parameters_fixed=0,
        full18_recovery=False, whole_prior_exclusion_proved=False,
        scope='Exact outer-circuit construction/checks; no global optical exclusion claimed',
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'risley_lattice/reduced_transfer_graph.py',
            'risley_lattice/output_geometry_bridge_2026_09_27.py',
            'experiments/global_recovery_2026_11_01/geometry/division_free_circuits.py',
            'experiments/global_recovery_2026_11_01/geometry/check_circuits.py')})
    with output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
