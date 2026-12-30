"""Actual-record recovery decisions for the independent-axis 18D problem.

SOLVED needs global exclusion over the original prior. NOT_RECOVERABLE needs
two physical explanations of the actual record separated by more than twice
the native accuracy. A search limit is UNRESOLVED. All guarantees use exact
sample times k/20, every observation, and the declared hard error allowance.
"""
import argparse
from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .decision_clock import _record, _parameters, assess_point_ideal, certify_actual_pair_ideal
from .model import LO, HI, NAMES


def _positive(value, name):
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in 'iuf' or not np.isfinite(raw) or raw <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return float(raw)


def _worker():
    request = json.loads(sys.stdin.read())
    # Old numerical routines may print diagnostics; keep the wire protocol JSON.
    with redirect_stdout(io.StringIO()):
        if request['operation'] == 'recover':
            from .recover import recover18
            result = recover18(request['positions'], eta=request['eta'],
                tolerance=request['tolerance'], certify=False)
        elif request['operation'] == 'ambiguity':
            from .ambiguity_search import find_actual_ambiguity
            result = find_actual_ambiguity(request['candidate'], request['positions'],
                eta=request['eta'], tolerance=request['tolerance'],
                clock='ideal_k_over_20', max_seconds=request['seconds'])
        else:
            raise ValueError('Unknown worker operation')
    print(json.dumps(result, allow_nan=False), flush=True)


def _bounded_worker(request, seconds):
    env = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[name] = '1'
    env['PYTHONPATH'] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)
    root = Path(__file__).resolve().parents[1]
    started = time.monotonic()
    child = subprocess.Popen([sys.executable, '-c',
        'from risley_lattice.decision import _worker; _worker()'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=root, env=env,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        stdout, stderr = child.communicate(json.dumps(request, allow_nan=False), timeout=seconds)
    except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
        return dict(status='unresolved', reason='hard_wall_limit', seconds=time.monotonic()-started)
    if child.returncode:
        return dict(status='unresolved', reason='worker_failed', exit_code=child.returncode,
                    diagnostic=stderr[-2000:], seconds=time.monotonic()-started)
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return dict(status='unresolved', reason='invalid_worker_response',
                    diagnostic=(stderr+'\n'+stdout)[-2000:])
    return dict(status='completed', result=result, seconds=time.monotonic()-started)


def decide18(pattern, *, eta, tolerance=0.001, candidate=None,
             fit_seconds=60., ambiguity_seconds=10., global_seconds=10):
    """Attempt recovery and decide its full-prior accuracy, without truth input.

    ``candidate`` is an optional numerical proposal, never a prior restriction.
    The default path searches from observations. Each numerical subprocess has
    an enforced wall limit. The global exact solver has its own bounded check;
    none of these limits turn unresolved questions into negative answers.
    Native tolerances are coordinatewise. A global guarantee is conditioned
    on the sampled independent-axis model, original prior and hard error bound.
    """
    started = time.monotonic()
    y = _record(pattern, eta)
    raw_tol = np.asarray(tolerance)
    if raw_tol.dtype.kind not in 'iuf' or raw_tol.shape not in ((), (18,)):
        raise ValueError('tolerance must be a real scalar or 18-vector')
    tol = np.broadcast_to(raw_tol.astype(float), (18,)).copy()
    if not np.isfinite(tol).all() or np.any(tol <= 0):
        raise ValueError('tolerance must be finite and positive')
    fit_seconds = _positive(fit_seconds, 'fit_seconds')
    ambiguity_seconds = _positive(ambiguity_seconds, 'ambiguity_seconds')
    if type(global_seconds) is not int or not 1 <= global_seconds <= 60:
        raise ValueError('global_seconds must be an integer from 1 to 60')
    x = None if candidate is None else _parameters(candidate).copy()
    root = Path(__file__).resolve().parent
    source_names = ('decision.py', 'decision_clock.py', 'ambiguity_search.py',
                    'global_decision.py', 'recover.py', 'solve.py', 'fmodel.py', 'ivx.py')
    out = dict(status='UNRESOLVED', can_recover=None, parameters=None,
        candidate_parameters=None, model='independent_axis', eta=float(eta),
        tolerance=tol.tolist(), native_names=list(NAMES),
        prior=dict(lower=LO.tolist(), upper=HI.tolist(), unknown_coordinates=18),
        grid=dict(clock='ideal_k_over_20', dt=[1, 20], n_samples=len(y), all_samples=True),
        record_sha256=hashlib.sha256(np.asarray(y, dtype='<f8').tobytes()).hexdigest(),
        budget=dict(fit_seconds=fit_seconds, ambiguity_seconds=ambiguity_seconds,
                    global_seconds=global_seconds,
                    global_budget_scope='exact backend call; excludes query compilation'),
        source_hashes={name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                       for name in source_names if (root/name).exists()}, stages={})

    def finish(reason):
        out.update(reason=reason, seconds=time.monotonic()-started)
        return out

    if x is None:
        # Cheap data-only proposal for constant scans, including flat-prism
        # degeneracy. This is checked against every sample and the full prior.
        flat = (LO+HI)/2
        flat[3:9] = 0.
        flat[14:16] = 0.
        flat[16:18] = np.clip(np.mean(y, axis=0), LO[16:18], HI[16:18])
        flat_check = assess_point_ideal(flat, y, eta=eta)
        if flat_check['status'] == 'proved_compatible':
            x = flat
            out['stages']['fit'] = dict(status='completed', route='constant_scan_proposal')
        elif len(y) < 81:
            return finish('spectral_initializer_requires_at_least_81_samples')
        else:
            fit = _bounded_worker(dict(operation='recover', positions=y.tolist(),
                eta=float(eta), tolerance=tol.tolist()), fit_seconds)
            out['stages']['fit'] = fit
            if fit['status'] != 'completed' or fit['result'].get('parameters') is None:
                return finish('numerical_recovery_unresolved')
            x = _parameters(fit['result']['parameters']).copy()
    else:
        out['stages']['fit'] = dict(status='not_requested', route='supplied_numerical_proposal')
    out['candidate_parameters'] = x.tolist()
    point = assess_point_ideal(x, y, eta=eta)
    out['stages']['candidate_compatibility'] = point
    if point['status'] != 'proved_compatible':
        return finish('candidate_not_proved_compatible_on_the_declared_clock')
    out['compatible_system_exists'] = True

    # Broad accuracies can already follow from the full prior, but still
    # require the actual compatible candidate established above.
    radii = [max(Fraction.from_float(float(v))-Fraction.from_float(float(lo)),
                 Fraction.from_float(float(hi))-Fraction.from_float(float(v)))
             for v, lo, hi in zip(x, LO, HI)]
    if all(r <= Fraction.from_float(float(t)) for r, t in zip(radii, tol)):
        out.update(status='SOLVED', can_recover=True, parameters=x.tolist(),
                   guaranteed_native_error_bounds=tol.tolist())
        out['stages']['global'] = dict(status='solved', evidence='entire_original_prior_within_tolerance',
                                      optical_exterior_solver_invoked=False)
        return finish('compatible_estimate_and_full_prior_containment')

    witness = _bounded_worker(dict(operation='ambiguity', positions=y.tolist(),
        candidate=x.tolist(), eta=float(eta), tolerance=tol.tolist(),
        seconds=ambiguity_seconds), ambiguity_seconds+3.)
    out['stages']['ambiguity'] = witness
    if witness['status'] == 'completed' and witness['result'].get('status') == 'proved_unrecoverable':
        a, b = witness['result']['endpoints']
        # Recheck against the parent's actual inputs; a status string alone
        # can never import a proof made for another record or tolerance.
        proof = certify_actual_pair_ideal(a, b, y, eta=eta, tolerance=tol)
        out['stages']['ambiguity_replay'] = proof
        if proof['actual_accuracy_impossible']:
            out.update(status='NOT_RECOVERABLE', can_recover=False,
                       ambiguity_endpoints=[a, b])
            return finish('two_physical_systems_fit_this_record_and_exceed_twice_the_accuracy')

    from .global_decision import global_decision18
    exact = lambda value: Fraction.from_float(float(value))
    subset = sorted(set([0, min(1, len(y)-1), min(2, len(y)-1), len(y)//2, len(y)-1]))
    decision = global_decision18(tuple(tuple(exact(v) for v in row) for row in y),
        eta=exact(eta), candidate=tuple(map(exact, x)), tolerance=tuple(map(exact, tol)),
        exterior_sample_indices=subset, grid='ideal_k_over_20',
        timeout_ms=max(1, global_seconds*700), hard_wall_seconds=global_seconds,
        exact_compatibility_fallback=False)
    out['stages']['global'] = decision
    if decision['status'] == 'solved':
        out.update(status='SOLVED', can_recover=True, parameters=x.tolist(),
                   guaranteed_native_error_bounds=tol.tolist())
        return finish('compatible_estimate_and_full_prior_exterior_exclusion')
    return finish('no_global_accuracy_or_actual_record_ambiguity_proof_within_budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON with positions, eta and optional tolerance/candidate')
    parser.add_argument('--output', type=Path, help='New JSON output file (existing files are refused)')
    parser.add_argument('--fit-seconds', type=float, default=60.)
    parser.add_argument('--ambiguity-seconds', type=float, default=10.)
    parser.add_argument('--global-seconds', type=int, default=10)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('Output already exists; choose a new evidence file')
    data = json.loads(args.input.read_text(encoding='utf-8-sig'))
    if data.get('grid', 'ideal_k_over_20') != 'ideal_k_over_20':
        parser.error('Only the declared ideal_k_over_20 clock is supported')
    result = decide18(data['positions'], eta=data['eta'], tolerance=data.get('tolerance', .001),
        candidate=data.get('candidate'), fit_seconds=args.fit_seconds,
        ambiguity_seconds=args.ambiguity_seconds, global_seconds=args.global_seconds)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output is not None:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(encoded+'\n')
        print(json.dumps(dict(status=result['status'], reason=result['reason'], output=str(args.output.resolve()))))
    else:
        print(encoded)


if __name__ == '__main__':
    main()
