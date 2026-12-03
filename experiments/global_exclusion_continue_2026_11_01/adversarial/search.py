"""Bounded numerical branch proposals; only full-record interval pairs prove NO."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DISCOVERY = ROOT/'experiments/global_recovery_2026_11_01/discovery'
sys.path.insert(0, str(ROOT))
if '--local-deps' in sys.argv:
    sys.path.insert(0, str(ROOT/'.codex-deps'))
import numpy as np
import scipy
from risley_lattice import model
from risley_lattice.model import LO, HI, vec2pat
from risley_lattice.separable import trf_separable
from risley_lattice.precision import polish_precision
from risley_lattice.decision_clock import assess_point_ideal, certify_actual_pair_ideal


def forbidden(*args, **kwargs):
    raise AssertionError('Generation and canonical sorting are forbidden in this search')
model.battery_cases = model.case_at = model.canon = forbidden


def sources():
    paths = [Path(__file__)] + [ROOT/'risley_lattice'/f'{n}.py'
        for n in ('model','separable','solve','precision','decision_clock','fmodel','ivx')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def proposals(x):
    result = []
    for order in itertools.permutations(range(3)):
        if order == (0,1,2):
            continue
        v = x.copy()
        for start in (0,3,6,9):
            v[start:start+3] = x[start:start+3][list(order)]
        result.append(dict(kind='physical_prism_permutation', permutation=list(order),
                           parameters=v.tolist()))
    for kind in ('signed_rotation_conjugate', 'wedge_sign_reversal'):
        for mask in range(1,8):
            v = x.copy()
            selected = [j for j in range(3) if mask & (1 << j)]
            if kind == 'signed_rotation_conjugate':
                v[selected] *= -1
                v[[6+j for j in selected]] *= -1
            else:
                v[[3+j for j in selected]] *= -1
            result.append(dict(kind=kind, changed_prisms=selected, parameters=v.tolist()))
    return result


def worker(index):
    record = json.loads((DISCOVERY/'record.json').read_text())
    original = np.array(json.loads((DISCOVERY/'candidate.json').read_text())['result']['parameters'])
    proposal = json.loads((HERE/'proposals.json').read_text())[index]
    x = np.array(proposal['parameters'])
    y = np.array(record['positions']); n = len(y); duration = n/20
    started = time.perf_counter()
    initial_mse = float(np.mean((vec2pat(x,n,duration)-y)**2))
    v, mse = trf_separable(x, y.ravel(), np.ones(2*n,bool), LO, HI,
                           max_nfev=250, n_pts=n, time_limit=duration)
    polished = False
    if mse < 1e-8:
        v, mse, history = polish_precision(v,y,max_steps=80)
        polished = True
    check = assess_point_ideal(v,y,eta=record['eta'])
    certificate = None
    impossible = False
    exact_separation = []
    if check['status'] == 'proved_compatible':
        certificate = certify_actual_pair_ideal(original,v,y,eta=record['eta'],tolerance=.001)
        exact_separation = [str(abs(F(float(a))-F(float(b)))/2) for a,b in zip(original,v)]
        # Fractions bind the requested exact 1/1000, not a rounded input target.
        impossible = bool(certificate['ambiguous_actual_observation'] and
            any(F(float(floor)) > F(1,1000) for floor in certificate['coordinate_floors']))
    result = dict(index=index, proposal=proposal, seconds=time.perf_counter()-started,
        initial_mse=initial_mse, mse=float(mse), precision_polish=polished,
        parameters=v.tolist(), max_native_distance_from_reference=float(np.max(abs(v-original))),
        point_check=check, pair_certificate=certificate,
        exact_native_tolerance='1/1000', exact_coordinate_half_separations=exact_separation,
        actual_record_accuracy_impossible=impossible, truth_read=False,
        fixed_physical_parameters=0, original_prior_retained=True,
        physical_order_postprocessing=False, source_hashes=sources())
    (HERE/f'proposal_{index:02d}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(index=index,mse=float(mse),seconds=result['seconds'],
        physical=check.get('physical_branch'), compatible=check['status'],
        distance=result['max_native_distance_from_reference'],impossible=impossible)),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-deps',action='store_true')
    parser.add_argument('--worker',type=int)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    if (HERE/'proposals.json').exists():
        raise FileExistsError('Completed proposal evidence will not be overwritten')
    x = np.array(json.loads((DISCOVERY/'candidate.json').read_text())['result']['parameters'])
    record = json.loads((DISCOVERY/'record.json').read_text())
    reference = assess_point_ideal(x,record['positions'],eta=record['eta'])
    assert reference['status'] == 'proved_compatible'
    variants = proposals(x)
    (HERE/'proposals.json').write_text(json.dumps(variants,indent=2))
    manifest = dict(record_sha256=hashlib.sha256((DISCOVERY/'record.json').read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256((DISCOVERY/'candidate.json').read_bytes()).hexdigest(),
        inputs_read=['discovery/record.json','discovery/candidate.json'],truth_read=False,
        exact_native_tolerance='1/1000', eta=str(F(record['eta'])),
        proposal_count=len(variants), per_proposal_wall_cap_seconds=12,
        overall_wall_cap_seconds=180, nfev_cap=250, reference=reference,
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        source_hashes_before_run=sources(), scope='Numerical proposals only; failures do not exclude branches')
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    started = time.perf_counter(); summary=[]
    with (HERE/'progress.jsonl').open('x') as log:
        for j in range(len(variants)):
            remaining = 180-(time.perf_counter()-started)
            if remaining <= 0:
                break
            cmd=[sys.executable,str(Path(__file__)), '--worker', str(j)]
            if args.local_deps:
                cmd.append('--local-deps')
            try:
                p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
                    timeout=min(12,remaining),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if p.returncode == 0:
                    row=json.loads(p.stdout.strip().splitlines()[-1])
                    row['process_status']='completed'
                else:
                    row=dict(index=j,process_status='failed',returncode=p.returncode,stderr=p.stderr[-4000:])
            except subprocess.TimeoutExpired:
                row=dict(index=j,process_status='timeout',scope='No exclusion inference')
            summary.append(row);log.write(json.dumps(row)+'\n');log.flush()
            print(json.dumps(row),flush=True)
            if row.get('impossible'):
                break
    (HERE/'summary.json').write_text(json.dumps(dict(results=summary,
        seconds=time.perf_counter()-started, actual_accuracy_impossible=any(r.get('impossible') for r in summary),
        global_uniqueness_proved=False),indent=2))


if __name__ == '__main__':
    main()
