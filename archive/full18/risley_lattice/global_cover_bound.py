"""Reusable native error bounds from the frozen complete original-prior cover.

This consumes an independently replayed exclusion receipt; it does not run a
new exclusion search. A cover proved for (y0, eta0) also covers every record y
with ||y-y0||_infinity + eta <= eta0. Every remaining component participates in
the native envelope. A small individual component is never a global bound.

The registered evidence is for the independent-axis model only. Hash checking
authenticates the saved replay and its complete dependency closure; it is not
a fresh execution of every historical optical proof.
"""
from fractions import Fraction as F
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from .model import LO, HI, NAMES

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/global_joint_exclusion_2026_11_01'
RECEIPT = BASE/'ibex/global_magnitude/signed_first_speed_half_01.independent.json'
RECEIPT_SHA = 'ab402f17e76f96884d7a2007975fc16ab30cec8239762cd5b60375021713ea1a'
GRID_SHA = 'd4d9e03d9608f4a5356e1d803505fbe00c2276b4bff758393d3e0d6e957c0a4f'
BEAM_SHA = '0ab306160f846fc5eaf81efa6d69c7ed7a85fb3a92779680d0d93f56e2e8713d'


def pair(value):
    value = F(value)
    return [value.numerator, value.denominator]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _path(name):
    path = (ROOT/name.replace('\\', '/')).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Proof dependency outside the repository')
    return path


def _dependencies(proof):
    bindings = {}
    for field in ('source_hashes', 'scan_input_hashes', 'scan_output_hashes',
                  'predecessor_dependency_hashes'):
        for name, expected in proof[field].items():
            path = _path(name)
            if path in bindings and bindings[path] != expected:
                raise ValueError('Conflicting completed-cover dependency')
            bindings[path] = expected
    summary = RECEIPT.with_name('signed_first_speed_half_01.json')
    bindings[summary] = proof['scan_summary_sha256']
    bindings[RECEIPT] = RECEIPT_SHA
    for path, expected in bindings.items():
        if sha(path) != expected:
            raise ValueError('Changed completed-cover dependency: '+str(path))
    return bindings


def _record(pattern):
    raw = np.asarray(pattern, dtype=object)
    if raw.ndim != 2 or raw.shape[1:] != (2,) or not len(raw):
        raise ValueError('Expected a nonempty real (n,2) record')
    for value in raw.flat:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating, F)):
            raise ValueError('Finite real numeric observations required')
        try:
            represented = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError('Finite binary64 observations required') from exc
        if not np.isfinite(represented):
            raise ValueError('Finite observations required')
        if isinstance(value, (int, np.integer)) and int(value) != represented:
            raise ValueError('Observation conversion would change an exact integer input')
        if isinstance(value, F) and F(represented) != value:
            raise ValueError('Observation conversion would change an exact rational input')
        if isinstance(value, np.floating) and value != type(value)(represented):
            raise ValueError('Observation conversion would lose input precision')
    return np.asarray(raw, dtype=float)


def _scalar(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('A nonnegative finite error allowance is required')
    if isinstance(value, F):
        answer = value
    else:
        raw = np.asarray(value)
        if raw.ndim or raw.dtype.kind not in 'iuf' or not np.isfinite(raw):
            raise ValueError('A nonnegative finite error allowance is required')
        if raw.dtype.kind in 'iu':
            answer = F(int(raw))
        else:
            represented = float(raw)
            if raw.dtype.itemsize > 8 and raw != np.asarray(represented, dtype=raw.dtype):
                raise ValueError('Error allowance conversion would lose input precision')
            answer = F(represented)
    if answer < 0:
        raise ValueError('A nonnegative finite error allowance is required')
    return answer


def envelope_bound(lower, upper, tolerance, *, evidence):
    """Exact arithmetic on an already authenticated complete outer envelope.

    Internal theorem consumer, not an authentication API for caller JSON.
    Returned float estimates have their representation error included.
    """
    lower, upper = tuple(map(F, lower)), tuple(map(F, upper))
    if len(lower) != 18 or len(upper) != 18 or any(a > b for a, b in zip(lower, upper)):
        raise ValueError('An ordered eighteen-coordinate envelope is required')
    raw = np.asarray(tolerance, dtype=object)
    if raw.shape not in ((), (18,)):
        raise ValueError('Tolerance must be a real scalar or eighteen-vector')
    tol = tuple(_scalar(v) for v in np.broadcast_to(raw, (18,)))
    if any(v <= 0 for v in tol):
        raise ValueError('Strictly positive native tolerances required')
    midpoint = [float((a+b)/2) for a, b in zip(lower, upper)]
    errors = [max(F(c)-a, b-F(c)) for a, b, c in zip(lower, upper, midpoint)]
    exact_radii = [(b-a)/2 for a, b in zip(lower, upper)]
    return dict(schema='complete_native_envelope_bound.v1', model='independent_axis',
        original_prior_preserved=True, unknown_coordinates=18, native_names=list(NAMES),
        envelope_lower_exact=list(map(pair, lower)), envelope_upper_exact=list(map(pair, upper)),
        estimate=midpoint, native_error_bounds_exact=list(map(pair, errors)),
        ideal_midpoint_error_bounds_exact=list(map(pair, exact_radii)),
        tolerance_exact=list(map(pair, tol)),
        within_requested_tolerance=all(b <= t for b, t in zip(errors, tol)),
        coordinates_within_tolerance=[b <= t for b, t in zip(errors, tol)],
        all_compatible_systems_enclosed=True, compatible_system_exists_proved=False,
        estimate_compatibility_proved=False,
        bound_assumption='At least one physical system in the original prior explains the record within its hard error allowance.',
        failed_bound_is_not_impossibility=True, consumer_source_sha256=sha(Path(__file__)), evidence=evidence)


def original_prior_bound(tolerance=F(1,1000)):
    return envelope_bound(map(F, LO), map(F, HI), tolerance,
        evidence=dict(method='original_native_prior', valid_for_every_record_and_noise_allowance=True))


def completed_cover_bound(pattern, *, eta, tolerance=F(1,1000)):
    """Validate the registered proof and return its reusable noise/error bound.

    Every compatible system for the supplied record is covered when the
    triangle-inequality noise test passes. Otherwise no saved cover is used.
    No candidate, nominal hardware, or synthetic truth is read.
    """
    y, allowance = _record(pattern), _scalar(eta)
    if sha(RECEIPT) != RECEIPT_SHA:
        raise ValueError('Changed independently replayed cover receipt')
    proof = json.loads(RECEIPT.read_text())
    required = ('complete_removed_retained_parent_partition',
                'full_original_native_prior_preserved_by_necessary_contractions',
                'all18_unknown_native_parameters', 'physical_order_preserved',
                'remaining_amplitude_bounds_are_necessary_outer_bounds')
    if (proof['status'] != 'CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or
            any(proof[k] is not True for k in required) or
            proof['phase_bins_per_prism'] != 16 or
            proof['native_speed_widths'] != ['1/800', '1/400', '1/400']):
        raise ValueError('Wrong completed-cover scope')
    record_path = ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if sha(record_path) != proof['record_sha256']:
        raise ValueError('Changed certified observation record')
    record = json.loads(record_path.read_text())
    if record['model'] != 'independent_axis' or record['prior_lower'] != LO.tolist() or record['prior_upper'] != HI.tolist():
        raise ValueError('Different model or original prior')
    reference = np.asarray(record['positions'], dtype=float)
    if y.shape != reference.shape:
        return dict(status='OUTSIDE_CERTIFIED_REGIME', reason='different_sample_count', bound=None)
    displacement = max(abs(F(float(a))-F(float(b))) for a,b in zip(y.flat, reference.flat))
    eta0 = F(record['eta'])
    ceiling = eta0-displacement
    regime = dict(reference_eta_exact=pair(eta0), record_displacement_exact=pair(displacement),
        current_record_noise_ceiling_exact=pair(ceiling) if ceiling >= 0 else None,
        threshold_closed=True, condition='max_abs(y-y_reference) + eta <= reference_eta',
        reference_record_sha256=proof['record_sha256'])
    if ceiling < 0 or allowance > ceiling:
        return dict(status='OUTSIDE_CERTIFIED_REGIME', reason='noise_or_record_outside_completed_cover',
                    noise_regime=regime, bound=None)
    bindings = _dependencies(proof)
    state_path = RECEIPT.with_name('signed_first_speed_half_01.remaining.bin')
    dtype = np.dtype([('key','<u8'), ('phase','<u4')]+
                     [(v+str(j), '<i8') for j in range(3) for v in ('a','b')])
    state = np.fromfile(state_path, dtype=dtype)
    code = state['key']*np.uint64(4096)+state['phase']
    if (state_path.stat().st_size % 60 or len(state) != proof['remaining_labelled_phase_grid_cells'] or
            not len(state) or np.any(state['phase'] >= 4096) or np.any(code[1:] <= code[:-1])):
        raise ValueError('Malformed retained complete cover')
    grid_path = BASE/'algebra/native_amplitude_angle_grid_v2.json'
    beam_path = BASE/'algebra/zero_face_full_beam_bounds_verified/bounds.npz'
    for path, expected in ((grid_path, GRID_SHA), (beam_path, BEAM_SHA)):
        if bindings.get(path) != expected or sha(path) != expected:
            raise ValueError('Necessary native bound missing from proof closure')
    # These imported mathematical sources are authenticated above.
    old_path = list(sys.path)
    try:
        sys.path[:0] = [str(BASE/'algebra'), str(BASE/'ibex'), str(BASE/'cover')]
        angles = importlib.import_module('native_amplitude_angles_v2')
        source_path = (BASE/'algebra/native_amplitude_angles_v2.py').resolve()
        if Path(angles.__file__).resolve() != source_path or bindings.get(source_path) != sha(source_path):
            raise ValueError('Imported angle verifier is not the authenticated source')
        grid = json.loads(grid_path.read_text())
        al, ah = angles.degree_indices(np.stack([state['a'+str(j)] for j in range(3)], axis=1),
                                      np.stack([state['b'+str(j)] for j in range(3)], axis=1), grid)
    finally:
        sys.path[:] = old_path
    key = state['key']//np.uint64(2)
    coarse, first, second = key//64, (key//8)%8, key%8
    categories = (coarse//1400**2, (coarse//1400)%1400, coarse%1400)
    if np.any(coarse >= 1400**3):
        raise ValueError('Invalid native speed key')
    lower, upper = list(map(F, LO)), list(map(F, HI))
    for j, category in enumerate(categories):
        n = 4*((category%700).astype(np.int64)-350)+2*((first>>j)&1).astype(np.int64)+((second>>j)&1).astype(np.int64)
        if j == 0:
            n = 2*n+(state['key']%2).astype(np.int64)
        denominator = 800 if j == 0 else 400
        lower[j], upper[j] = F(int(n.min()), denominator), F(int(n.max())+1, denominator)
        signed_lo = np.where(category >= 700, al[:,j], -ah[:,j])
        signed_hi = np.where(category >= 700, ah[:,j], -al[:,j])
        lower[3+j], upper[3+j] = F(int(signed_lo.min()),128), F(int(signed_hi.max()),128)
        phase = ((state['phase']>>(4*j))&15).astype(np.int64)
        lower[6+j], upper[6+j] = -18+F(9*int(phase.min()),4), -18+F(9*(int(phase.max())+1),4)
    with np.load(beam_path, allow_pickle=False) as archive:
        beam_codes = archive['key']*np.uint64(512)+archive['phase']
        phase8 = sum((((state['phase']>>(4*j))&15)//2) << (3*j) for j in range(3))
        parent_codes = key*np.uint64(512)+phase8
        at = np.searchsorted(beam_codes, parent_codes)
        if np.any(at >= len(beam_codes)) or np.any(beam_codes[at] != parent_codes):
            raise ValueError('Missing necessary ancestor beam bound')
        bl, bh = archive['beam_lower_eighth_degrees'][at], archive['beam_upper_eighth_degrees'][at]
        for j in range(2):
            lower[14+j], upper[14+j] = F(int(bl[:,j].min()),8), F(int(bh[:,j].max()),8)
    if any(not F(a) <= b <= c <= F(d) for a,b,c,d in zip(LO, lower, upper, HI)):
        raise ValueError('Native envelope escaped original prior')
    bound = envelope_bound(lower, upper, tolerance, evidence=dict(
        method='all_components_of_authenticated_complete_prior_cover', receipt_sha256=RECEIPT_SHA,
        retained_labels=len(state), dependencies_checked=len(bindings),
        historical_arithmetic_replay_authenticated=True, historical_arithmetic_freshly_replayed=False,
        angle_endpoint_proof_replayed_in_this_process=True, candidate_or_truth_read=False))
    return dict(status='CERTIFIED_GLOBAL_ERROR_BOUND', noise_regime=regime, bound=bound)
