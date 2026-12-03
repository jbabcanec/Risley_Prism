"""Bounded actual-optical and exact logical controls for the global API."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import argparse
from fractions import Fraction as F
import hashlib
import json
import time
from unittest.mock import patch

from risley_lattice.global_decision import global_decision18, build_exterior_query
import risley_lattice.global_decision as G

HERE = Path(__file__).resolve().parent
FLAT = [F(0)]*9 + [F(3, 2)]*3 + [F(125), F(17, 2)] + [F(0)]*4
BROAD = [F(7, 2)]*3 + [F(18)]*6 + [F(1, 2)]*3 + [F(75), F(13, 2), F(25), F(25), F(5), F(5)]


def run(name, function):
    started = time.perf_counter()
    result = function()
    result['test_seconds'] = time.perf_counter()-started
    (HERE/(name+'.json')).write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(test=name, status=result.get('status'),
        stage=result.get('stage'), candidate=result.get('candidate_compatibility', {}).get('status'),
        exterior=result.get('full_prior_exterior', {}).get('status'),
        backend_invocations=result.get('backend_invocations'), seconds=result['test_seconds'])), flush=True)
    return result


def controls():
    y = [[F(0), F(0)] for _ in range(200)]
    positive = run('positive_prior_containment', lambda: global_decision18(
        y, eta=F(1, 10**7), candidate=FLAT, tolerance=BROAD))
    assert positive['status'] == 'solved' and positive['backend_invocations'] == 0
    assert positive['full_prior_exterior']['method'] == 'exact_native_prior_containment'
    bad = [pair[:] for pair in y]
    bad[-1][0] = F(1)
    rejected = run('full_record_candidate_rejection', lambda: global_decision18(
        bad, eta=F(1, 10**7), candidate=FLAT, tolerance=BROAD,
        exterior_sample_indices=(0, 1)))
    assert rejected['status'] == 'unresolved'
    assert rejected['candidate_compatibility']['status'] == 'proved_incompatible'
    tol = BROAD[:]
    tol[12] = F(1, 1000)
    with patch.object(G.backend, 'solve_smt2', return_value={'status': 'unknown', 'reason': 'test resource limit'}):
        unknown = run('unknown_never_promotes', lambda: global_decision18(
            y, eta=F(1, 10**7), candidate=FLAT, tolerance=tol, exterior_sample_indices=(0,)))
    assert unknown['status'] == 'unresolved' and not unknown['global_accuracy_proved']
    errors = []
    for changes in (dict(grid='binary64_arange'), dict(exterior_sample_indices=(201,)),
                    dict(eta=1e-7), dict(tolerance=F(0))):
        args = dict(eta=F(1, 10**7), candidate=FLAT, tolerance=BROAD)
        args.update(changes)
        try:
            global_decision18(y, **args)
        except (ValueError, TypeError):
            errors.append(True)
        else:
            errors.append(False)
    assert all(errors)
    (HERE/'control_assertions.json').write_text(json.dumps(dict(all_passed=True,
        invalid_input_controls=len(errors), positive_scope='Whole-prior tolerance coverage, not useful .001 recovery'), indent=2))


def flat_query():
    y = [[F(0), F(0)] for _ in range(2)]
    tol = BROAD[:]
    tol[12] = F(1, 1000)
    query = build_exterior_query(y, eta=F(1, 10**7), candidate=FLAT, tolerance=tol)
    (HERE/'flat_exterior.smt2').write_bytes(query['smt2'].encode('utf-8'))
    result = run('actual_flat_exterior', lambda: global_decision18(
        y, eta=F(1, 10**7), candidate=FLAT, tolerance=tol,
        timeout_ms=3000, memory_mb=512, hard_wall_seconds=6))
    assert result['status'] == 'unresolved'  # The free screen-distance fiber exists.


def nonflat_query():
    from risley_lattice.model import battery_cases, vec2pat
    saved = ROOT/'experiments/solver_finish_2026_11_01/agent_diagnostics/raw_line_i17_pencil_raw_400.json'
    candidate = [F.from_float(v) for v in json.loads(saved.read_text())['x']]
    # Truth is used only to regenerate the stored diagnostic's input record;
    # the candidate above was recovered observation-only in that earlier run.
    y = [[F.from_float(float(v)) for v in pair] for pair in vec2pat(battery_cases()[17])]
    query = build_exterior_query(y, eta=F(1, 10**7), candidate=candidate,
                                 tolerance=F(1, 1000), exterior_sample_indices=(0, 1, 2))
    (HERE/'nonflat_exterior.smt2').write_bytes(query['smt2'].encode('utf-8'))
    result = run('actual_nonflat_exterior', lambda: global_decision18(
        y, eta=F(1, 10**7), candidate=candidate, tolerance=F(1, 1000),
        exterior_sample_indices=(0, 1, 2), timeout_ms=3000,
        memory_mb=512, hard_wall_seconds=6))
    result['candidate_source_sha256'] = hashlib.sha256(saved.read_bytes()).hexdigest()
    result['candidate_was_generated_by_observation_only_solver'] = True
    (HERE/'actual_nonflat_exterior.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('controls', 'flat', 'nonflat'))
    args = ap.parse_args()
    {'controls': controls, 'flat': flat_query, 'nonflat': nonflat_query}[args.mode]()
