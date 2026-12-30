"""Certified necessary speed/sign cuts for a registered observation regime.

The cuts project EVERY retained region of the completed original-prior
exclusion cover. They are consequences of the supplied observations, never
extra priors or candidate-dependent assumptions. Every physical ordering
present in the cover is retained. General records outside the proved transfer
condition receive no cuts.

Historical arithmetic is authenticated by its pinned independent replay and
complete dependency closure, not rerun here. The projection and directed
tangent endpoint arithmetic are freshly computed. No candidate or truth file
is read. This registered cover concerns the independent-axis model only.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

import numpy as np

from . import global_cover_bound as evidence
from .exact_native_accuracy import rational, symbol
from .exact_prior import TRANSFORMED_NAMES
from .model import LO, HI
from .validated_arithmetic import DyadicContext


MODEL = 'independent_axis'
GRID = 'ideal_k_over_20'
SCHEMA = 'data_derived_full_prior_speed_cuts.v1'
RECEIPT_SHA = 'ab402f17e76f96884d7a2007975fc16ab30cec8239762cd5b60375021713ea1a'
RECORD = evidence.ROOT / 'experiments/global_recovery_2026_11_01/discovery/record.json'
EXPECTED_LABELS = 432554
EXPECTED_DEPENDENCIES = 433
STATE_DTYPE = np.dtype([('key', '<u8'), ('phase', '<u4')]
                      + [(v + str(j), '<i8') for j in range(3) for v in ('a', 'b')])


def _pair(value):
    return [value.numerator, value.denominator]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _exact(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + ' must be a finite real number')
    if isinstance(value, F):
        return value
    if isinstance(value, (int, np.integer)):
        return F(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        converted = float(value)
        if not np.isfinite(converted) or value != type(value)(converted):
            raise ValueError(name + ' conversion would lose precision')
        return F(converted)
    raise ValueError(name + ' must be a finite real int, float or Fraction')


def _observations(values):
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 2 or raw.shape[1] != 2 or not len(raw):
        raise ValueError('Expected a nonempty two-coordinate observation record')
    return tuple(tuple(_exact(v, 'observation') for v in row) for row in raw)


def _mappings(values):
    values = [values] if isinstance(values, Mapping) else list(values)
    if not 1 <= len(values) <= 2:
        raise ValueError('One or two complete physical-symbol mappings are required')
    result, used = [], set()
    for mapping in values:
        if not isinstance(mapping, Mapping) or set(mapping) != set(TRANSFORMED_NAMES):
            raise ValueError('Each mapping must contain all eighteen transformed physical coordinates')
        checked = {name: symbol(mapping[name]) for name in TRANSFORMED_NAMES}
        names = set(checked.values())
        if len(names) != 18 or names & used:
            raise ValueError('Physical coordinates and optical copies must have distinct symbols')
        used.update(names); result.append(checked)
    return result


def _registered_inputs():
    receipt_bytes = evidence.RECEIPT.read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != RECEIPT_SHA:
        raise ValueError('Changed independent complete-cover replay receipt')
    proof = json.loads(receipt_bytes)
    required = ('complete_removed_retained_parent_partition',
                'full_original_native_prior_preserved_by_necessary_contractions',
                'all18_unknown_native_parameters', 'physical_order_preserved',
                'remaining_amplitude_bounds_are_necessary_outer_bounds')
    if (proof['status'] != 'CERTIFIED_PARTIAL_GLOBAL_EXCLUSION'
            or any(proof.get(name) is not True for name in required)
            or proof['remaining_labelled_phase_grid_cells'] != EXPECTED_LABELS
            or proof['remaining_native_grid_cells'] != 3718
            or proof['native_key_encoding'] != 'parent_depth2_native_key*2+first_speed_child_bit'
            or proof['phase_bins_per_prism'] != 16
            or proof['native_speed_widths'] != ['1/800', '1/400', '1/400']):
        raise ValueError('Unsupported completed-cover scope')
    record_bytes = RECORD.read_bytes()
    if hashlib.sha256(record_bytes).hexdigest() != proof['record_sha256']:
        raise ValueError('Changed registered observation record')
    record = json.loads(record_bytes)
    if (record['model'] != MODEL or record['clock'] != GRID or record['n_samples'] != 200
            or record['prior_lower'] != LO.tolist() or record['prior_upper'] != HI.tolist()):
        raise ValueError('Registered record has a different model, clock or original prior')
    # The record explicitly declares binary64 observations and allowance;
    # ordinary JSON parsing followed by Fraction preserves that convention.
    reference = _observations(record['positions'])
    return proof, reference, _exact(record['eta'], 'reference eta')


def _merge_bins(values):
    """Merge all consecutive closed grid cells [n,n+1], without filling gaps."""
    bands = []
    for n in map(int, np.unique(values)):
        if bands and n == bands[-1][1]:
            bands[-1][1] = n + 1
        else:
            bands.append([n, n + 1])
    return bands


def _project_state(state):
    if (not len(state) or state.dtype != STATE_DTYPE
            or np.any(state['key'] >= np.uint64(128 * 1400**3))
            or np.any(state['phase'] >= 4096)):
        raise ValueError('Invalid retained speed/phase state')
    codes = state['key'] * np.uint64(4096) + state['phase']
    if np.any(codes[1:] <= codes[:-1]):
        raise ValueError('Retained speed/phase labels must be strictly ordered and distinct')
    old = state['key'] // np.uint64(2)
    coarse, first, second = old // 64, (old // 8) % 8, old % 8
    categories = (coarse // 1400**2, (coarse // 1400) % 1400, coarse % 1400)
    assignments = np.full((len(state), 3), -1, dtype=np.int16)
    all_bands = []
    for j, category in enumerate(categories):
        n = (4 * ((category % 700).astype(np.int64) - 350)
             + 2 * ((first >> j) & 1).astype(np.int64)
             + ((second >> j) & 1).astype(np.int64))
        if j == 0:
            n = 2 * n + (state['key'] % 2).astype(np.int64)
        denominator = 800 if j == 0 else 400
        positive = category >= 700
        bands = []
        for sign in (-1, 1):
            selected = positive if sign == 1 else ~positive
            for lower, upper in _merge_bins(n[selected]):
                bands.append(dict(prism=j + 1, wedge_sign=sign, lower_bin=lower,
                    upper_bin_exclusive=upper, grid_denominator=denominator,
                    native_lower_exact=_pair(F(lower, denominator)),
                    native_upper_exact=_pair(F(upper, denominator)),
                    native_interval_closed=True))
        bands.sort(key=lambda band: (band['lower_bin'], band['wedge_sign']))
        for band_id, band in enumerate(bands):
            band['band_id'] = band_id
            selected = ((positive if band['wedge_sign'] == 1 else ~positive)
                        & (n >= band['lower_bin']) & (n < band['upper_bin_exclusive']))
            if np.any(assignments[selected, j] != -1):
                raise ValueError('A retained grid cell maps to multiple projected bands')
            assignments[selected, j] = band_id
            band['retained_labels'] = int(np.count_nonzero(selected))
            if np.any(n[selected] + 1 > band['upper_bin_exclusive']):
                raise ValueError('Projected band fails to cover a closed native cell')
        if np.any(assignments[:, j] < 0):
            raise ValueError('A retained label was omitted from the native projection')
        if sum(band['retained_labels'] for band in bands) != len(state):
            raise ValueError('Projected prism label accounting failed')
        all_bands.append(bands)
    joint, counts = np.unique(assignments, axis=0, return_counts=True)
    if int(counts.sum()) != len(state):
        raise ValueError('Joint projection lost a retained label')
    return all_bands, [dict(band_ids=list(map(int, row)), retained_labels=int(count))
                       for row, count in zip(joint, counts)]


def _tangent_endpoints(bands):
    context = DyadicContext(128)
    cache = {}

    def enclose(endpoint):
        if endpoint not in cache:
            # sincos_turns(q) evaluates sin/cos(2*pi*q), so q=N/40.
            sine, cosine = context.sincos_turns(endpoint / 40)
            if cosine.lower <= 0:
                raise ArithmeticError('Speed tangent denominator is not positive')
            tangent = sine / cosine
            cache[endpoint] = [tangent.lower, tangent.upper]
        return cache[endpoint]

    for prism in bands:
        for band in prism:
            lower = F(*band['native_lower_exact']); upper = F(*band['native_upper_exact'])
            if not F(-7, 2) <= lower < upper <= F(7, 2):
                raise ValueError('Projected band escaped the original speed prior')
            lo, hi = enclose(lower), enclose(upper)
            band['lower_tangent_enclosure_exact'] = list(map(_pair, lo))
            band['upper_tangent_enclosure_exact'] = list(map(_pair, hi))
            band['encoded_h_lower_exact'] = _pair(lo[0])
            band['encoded_h_upper_exact'] = _pair(hi[1])
    return len(cache)


def _prepare_payload(observations, *, eta, model, grid, sample_indices):
    y = _observations(observations); allowance = _exact(eta, 'eta')
    if allowance < 0:
        raise ValueError('eta must be nonnegative')
    indices = tuple(range(len(y))) if sample_indices is None else tuple(sample_indices)
    if (len(indices) != len(y) or any(type(k) is not int or k < 0 for k in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('Distinct nonnegative sample indices are required')
    binding = dict(model=model, grid=grid, observations_exact=[list(map(_pair, row)) for row in y],
                   eta_exact=_pair(allowance), sample_indices=list(indices))
    result = dict(schema=SCHEMA, status='NOT_APPLICABLE', assertions=[], assertion_expressions=[],
        input_binding=binding, input_sha256=_digest(binding),
        original_full_prior_preserved=True, added_prior_assumptions=False,
        candidate_or_truth_input_used=False, calibrated_coordinates=[],
        constraints_are_necessary_data_consequences=True,
        global_recovery_proved=False, physical_feasibility_proved=False)
    if model != MODEL or grid != GRID:
        return dict(result, reason='registered_cover_has_different_model_or_clock')
    proof, reference, eta0 = _registered_inputs()
    if len(y) != len(reference) or indices != tuple(range(len(reference))):
        return dict(result, reason='registered_cover_requires_all_200_original_sample_indices')
    displacement = max(abs(a - b) for row, ref in zip(y, reference) for a, b in zip(row, ref))
    result['transfer'] = dict(condition='max_abs(y-y_reference) + eta <= reference_eta',
        reference_record_sha256=proof['record_sha256'], reference_eta_exact=_pair(eta0),
        record_displacement_exact=_pair(displacement), current_eta_exact=_pair(allowance),
        total_error_exact=_pair(displacement + allowance),
        residual_slack_exact=_pair(eta0 - displacement - allowance), threshold_closed=True)
    if displacement + allowance > eta0:
        return dict(result, reason='outside_certified_observation_transfer_regime')

    dependencies = evidence._dependencies(proof)
    if len(dependencies) != EXPECTED_DEPENDENCIES:
        raise ValueError('Registered complete proof dependency closure changed')
    state_path = evidence.RECEIPT.with_name('signed_first_speed_half_01.remaining.bin')
    raw_state = state_path.read_bytes()
    if (hashlib.sha256(raw_state).hexdigest() != dependencies.get(state_path)
            or len(raw_state) != STATE_DTYPE.itemsize * EXPECTED_LABELS):
        raise ValueError('Retained state differs from the authenticated complete cover')
    state = np.frombuffer(raw_state, dtype=STATE_DTYPE)
    bands, joint = _project_state(state)
    endpoint_count = _tangent_endpoints(bands)
    sources = {str(path.relative_to(evidence.ROOT)).replace('\\', '/'): evidence.sha(path)
               for path in (Path(__file__), Path(evidence.__file__),
                            Path(__file__).with_name('exact_native_accuracy.py'),
                            Path(__file__).with_name('exact_prior.py'),
                            Path(__file__).with_name('validated_arithmetic.py'))}
    dependency_hashes = {str(path.relative_to(evidence.ROOT)).replace('\\', '/'): value
                         for path, value in dependencies.items()}
    result.update(status='APPLIED', reason='complete_cover_projects_to_necessary_ordered_speed_bands',
        bands=bands, joint_assignments=joint,
        retained_labels_projected=len(state), retained_speed_keys=int(len(np.unique(state['key']))),
        projected_band_counts=[len(rows) for rows in bands], joint_assignment_count=len(joint),
        every_retained_label_projected=True, projected_joint_counts_sum=sum(row['retained_labels'] for row in joint),
        closed_native_grid_cells_preserved=True, physical_prism_order_preserved=True,
        no_permutation_symmetry_assumed=True, zero_wedge_sign_boundaries_retained=True,
        tangent_precision_bits=128, distinct_native_tangent_endpoints=endpoint_count,
        receipt_sha256=RECEIPT_SHA, dependencies_checked=len(dependencies),
        dependency_hashes=dependency_hashes, dependency_binding_sha256=_digest(dependency_hashes),
        historical_arithmetic_replay_authenticated=True, historical_arithmetic_freshly_replayed=False,
        projection_and_tangent_endpoints_freshly_checked=True,
        source_hashes=sources)
    return result


_PREPARED_CONSTRUCTOR = object()


@dataclass(frozen=True, init=False)
class PreparedSpeedCuts:
    """Immutable in-process snapshot produced by prepare_necessary_speed_cuts.

    This is not an imported JSON-proof authentication interface. The JSON
    string is the private immutable storage; public evidence/render access
    returns independent dictionaries, so callers cannot change later renders.
    """
    _payload_json: str

    def __init__(self, payload_json, *, _authorization=None):
        if _authorization is not _PREPARED_CONSTRUCTOR:
            raise TypeError('Use prepare_necessary_speed_cuts; imported proof snapshots are not accepted')
        object.__setattr__(self, '_payload_json', payload_json)

    @property
    def evidence(self):
        return json.loads(self._payload_json)

    @property
    def status(self):
        return self.evidence['status']

    def render(self, physical_mappings):
        mappings = _mappings(physical_mappings)
        result = self.evidence
        result['physical_mappings'] = mappings
        if result['status'] != 'APPLIED':
            return result
        expressions = []
        for mapping in mappings:
            choices = []
            for assignment in result['joint_assignments']:
                terms = []
                for j, band_id in enumerate(assignment['band_ids']):
                    band = result['bands'][j][band_id]
                    h, a = mapping['h' + str(j + 1)], mapping['a' + str(j + 1)]
                    terms.extend((f'(>= {h} {rational(F(*band["encoded_h_lower_exact"]))})',
                                  f'(<= {h} {rational(F(*band["encoded_h_upper_exact"]))})',
                                  f'({">=" if band["wedge_sign"] == 1 else "<="} {a} 0)'))
                choices.append('(and ' + ' '.join(terms) + ')')
            expressions.append('(or ' + ' '.join(choices) + ')')
        result.update(assertion_expressions=expressions,
                      assertions=['(assert ' + item + ')' for item in expressions])
        return result


def prepare_necessary_speed_cuts(observations, *, eta, model=MODEL, grid=GRID,
                                 sample_indices=None):
    """Authenticate/project once; the returned snapshot renders multiple queries.

    No caller-supplied proof token is accepted. Each applicable preparation
    rechecks the pinned receipt, all 433 dependencies and every retained
    label, then computes the projection and 128-bit tangent endpoints.
    Applicability is the exact closed triangle-inequality condition. Fraction
    observations are compared without rounding to binary64.
    """
    payload = _prepare_payload(observations, eta=eta, model=model, grid=grid,
                               sample_indices=sample_indices)
    return PreparedSpeedCuts(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                        allow_nan=False), _authorization=_PREPARED_CONSTRUCTOR)


def build_necessary_speed_cuts(observations, *, eta, physical_mappings,
                               model=MODEL, grid=GRID, sample_indices=None):
    """Convenience API returning one or two optical-copy assertion sets."""
    mappings = _mappings(physical_mappings)
    return prepare_necessary_speed_cuts(observations, eta=eta, model=model, grid=grid,
                                        sample_indices=sample_indices).render(mappings)
