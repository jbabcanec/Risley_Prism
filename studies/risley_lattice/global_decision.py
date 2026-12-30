"""Candidate-directed global accuracy checks for the independent-axis model.

The competitor always ranges over the original eighteen-parameter prior.
The native candidate +/- tolerance window is used only to define the exterior
to exclude, never as an input prior. A positive result additionally requires
the candidate itself to fit every supplied observation on the ideal k/20 clock.

Exact NLSAT UNSAT is trusted solver evidence, not an independently checked
proof. Resource failures remain unresolved. This is not a complete practical
inverse, and finding a competitor does not by itself prove accuracy impossible.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

import numpy as np

from . import exact_smt_graph as optical
from . import exact_native_accuracy as native
from . import exact_real_backend as backend
from .exact_prior import export_prior
from .ivx import MarginError, msub, ihi, ilo


GRID = 'ideal_k_over_20'
MODEL = 'independent_axis'


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError('Use exact int/Fraction inputs; explicitly convert stored floats with Fraction.from_float')
    return F(value)


def _pair(q):
    return [q.numerator, q.denominator]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ('global_decision', 'decision_clock', 'exact_smt_graph',
             'exact_native_accuracy', 'exact_prior', 'exact_real_backend', 'fmodel', 'ivx')
    return {f'risley_lattice/{name}.py': hashlib.sha256(
        (root/'risley_lattice'/f'{name}.py').read_bytes()).hexdigest() for name in names}


def _inputs(observations, eta, candidate, tolerance, sample_indices, exterior_sample_indices, grid):
    if grid != GRID:
        raise ValueError('This exact optical graph supports only the ideal_k_over_20 clock')
    y = tuple(tuple(_q(v) for v in row) for row in observations)
    if not y or any(len(row) != 2 for row in y):
        raise ValueError('A nonempty exact two-coordinate observation record is required')
    indices = tuple(range(len(y))) if sample_indices is None else tuple(sample_indices)
    if (len(indices) != len(y) or len(set(indices)) != len(indices)
            or any(type(k) is not int or k < 0 for k in indices)):
        raise ValueError('Sample indices must be distinct nonnegative integers, one per observation')
    exterior = indices if exterior_sample_indices is None else tuple(exterior_sample_indices)
    if (not exterior or len(set(exterior)) != len(exterior)
            or any(type(k) is not int or k not in indices for k in exterior)):
        raise ValueError('Exterior sample indices must be a nonempty subset of the supplied record')
    eta = _q(eta)
    if eta < 0:
        raise ValueError('eta must be nonnegative')
    x = tuple(_q(v) for v in candidate)
    if isinstance(tolerance, (int, F)) and not isinstance(tolerance, bool):
        tol = (_q(tolerance),)*18
    else:
        tol = tuple(_q(v) for v in tolerance)
    if len(x) != 18 or len(tol) != 18 or any(t <= 0 for t in tol):
        raise ValueError('Eighteen native parameters and positive native tolerances are required')
    prior = export_prior()
    for value, row in zip(x, prior['coordinates']):
        lower, upper = (F(*v) for v in row['native_interval'])
        if not lower <= value <= upper:
            raise ValueError('Candidate is outside the original native prior: '+row['native_name'])
    record = dict(zip(indices, y))
    binding = dict(model=MODEL, grid=GRID, prior_profile='original_binary64',
                   observations=[[k, [_pair(v) for v in row]] for k, row in zip(indices, y)],
                   eta=_pair(eta), candidate_native=[_pair(v) for v in x],
                   native_tolerances=[_pair(v) for v in tol],
                   exterior_sample_indices=list(exterior))
    return dict(y=y, record=record, indices=indices, exterior=exterior,
                eta=eta, candidate=x, tolerance=tol, prior=prior,
                binding=binding, input_sha256=_digest(binding))


class _NativeConstants:
    """Exact monotone native-to-transformed thresholds on the original prior."""
    def __init__(self, prefix):
        self.prefix = prefix
        self.cache = {}
        self.declarations = []
        self.assertions = []

    def value(self, index, native_value):
        if index < 3:
            angle = native_value/20
        elif index < 6 or index in (14, 15):
            angle = native_value/180
        elif index < 9:
            angle = native_value/360
        else:
            return native.rational(native_value)
        if not angle:
            return '0'
        positive = abs(angle)
        if positive not in self.cache:
            c = _compact_tangent_constant(f'{self.prefix}_tan{len(self.cache)}', positive)
            self.declarations.extend(f'(declare-fun {s} () Real)' for s in c['declarations'])
            self.assertions.extend(f'(assert {a})' for a in c['assertions'])
            self.cache[positive] = c['symbol']
        name = self.cache[positive]
        return name if angle > 0 else f'(- {name})'


def _compact_tangent_constant(name, angle):
    """Same exact tangent as the existing compiler, with shorter isolators.

    Outward dyadic rounding preserves the strict Taylor enclosure. Requiring
    width < 3/q preserves its root-isolation proof; this changes neither the
    algebraic constant nor the native accuracy window. Polynomial degree can
    still be enormous despite the compact repeated-squaring representation.
    """
    descriptor = native.tangent_isolator(angle)
    lower, upper = descriptor['isolating_interval']
    q = descriptor['exponent']
    bits = max(64, q.bit_length()+16)
    while True:
        scale = 1 << bits
        lo = F((lower*scale).__floor__(), scale)
        hi = F((upper*scale).__ceil__(), scale)
        if 0 < lo < hi and hi-lo < F(3, q):
            break
        bits *= 2
        if bits > 4096:
            raise RuntimeError('Compact exact tangent isolator exceeded its bit budget')
    declarations, assertions, counter = [name], [], 0

    def multiply(left, right):
        nonlocal counter
        counter += 1
        re, im = f'{name}_m{counter}_re', f'{name}_m{counter}_im'
        declarations.extend((re, im))
        a, b = left
        c, d = right
        assertions.extend((f'(= {re} (- (* {a} {c}) (* {b} {d})))',
                           f'(= {im} (+ (* {a} {d}) (* {b} {c})))'))
        return re, im

    result, base, exponent = ('1', '0'), ('1', name), q
    while exponent:
        if exponent & 1:
            result = multiply(result, base)
        exponent >>= 1
        if exponent:
            base = multiply(base, base)
    assertions.extend((f'(> {name} {native.rational(lo)})',
                       f'(< {name} {native.rational(hi)})', f'(= {result[1]} 0)'))
    return dict(symbol=name, declarations=declarations, assertions=assertions)


def _window(context, mapping, constants):
    clauses, sides = [], []
    for j, (x, tau, row) in enumerate(zip(context['candidate'], context['tolerance'],
                                         context['prior']['coordinates'])):
        lo, hi = (F(*v) for v in row['native_interval'])
        name = mapping[row['transformed_name']]
        # These are strict exterior conditions: equality meets <= tolerance.
        for side, threshold, active, op in (
                ('lower', x-tau, x-tau > lo, '<'),
                ('upper', x+tau, x+tau < hi, '>')):
            if active:
                clauses.append(f'({op} {name} {constants.value(j, threshold)})')
                sides.append(dict(coordinate=j, native_name=row['native_name'],
                                  side=side, strict=True, threshold=_pair(threshold)))
    return ('false' if not clauses else '(or '+' '.join(clauses)+')'), sides


def _query(context, *, candidate_only=False):
    indices = context['indices'] if candidate_only else context['exterior']
    record = {k: context['record'][k] for k in indices}
    graph = optical.export_graph(indices, prefix='candidate_' if candidate_only else 'competitor_',
                                 observations=record, eta=context['eta'])
    if graph['metadata']['coordinate_prior'] != context['prior']:
        raise AssertionError('Exact original-prior binding changed')
    mapping = graph['metadata']['physical_symbol_mapping']
    constants = _NativeConstants('fixed_center' if candidate_only else 'accuracy_window')
    if candidate_only:
        clauses = [f'(= {mapping[row["transformed_name"]]} {constants.value(j, value)})'
                   for j, (value, row) in enumerate(zip(context['candidate'],
                                                       context['prior']['coordinates']))]
        extra, sides = '(and '+' '.join(clauses)+')', []
    else:
        extra, sides = _window(context, mapping, constants)
    text = '\n'.join(['(set-logic QF_NRA)']+graph['declarations']+constants.declarations+
                     graph['definitions']+graph['assertions']+constants.assertions+
                     [f'(assert {extra})'])+'\n'
    return dict(smt2=text, model_names=graph['physical_variables'],
                physical_mapping=mapping, query_sha256=hashlib.sha256(text.encode()).hexdigest(),
                input_sha256=context['input_sha256'], candidate_fixed=candidate_only,
                full_original_prior=True, sample_indices=list(indices),
                active_exterior_sides=sides, prior_containment_only=not candidate_only and not sides,
                graph_statistics=graph['metadata']['statistics'],
                graph_source_hashes=graph['metadata']['source_hashes'])


def build_exterior_query(observations, *, eta, candidate, tolerance,
                         sample_indices=None, exterior_sample_indices=None, grid=GRID):
    """Export one exact QF-NRA competitor query, without evaluating or solving.

    All physical coordinates of the competitor remain unknown. Native angular
    thresholds are exact algebraic tangents, never rounded transcendental caps.
    A subset UNSAT excludes the full-record exterior; a subset SAT does not
    establish full-record compatibility of the returned algebraic model.
    """
    context = _inputs(observations, eta, candidate, tolerance, sample_indices,
                      exterior_sample_indices, grid)
    return dict(_query(context), input_binding=context['binding'], source_hashes=_source_hashes())


def _interval_candidate(context):
    """Try existence on the exact clock; never trust an externally supplied flag."""
    from .decision_clock import forward_point_ideal
    try:
        x = np.array([float(v) for v in context['candidate']])
        if (not np.isfinite(x).all() or any(F.from_float(float(a)) != b
                                           for a, b in zip(x, context['candidate']))):
            return dict(status='inconclusive', reason='Native center not exactly representable in binary64')
        # The ideal-clock oracle currently uses a prefix. Checking extra times
        # strengthens a successful branch check; a failure there is inconclusive.
        if max(context['indices']) >= 10000:
            return dict(status='inconclusive', reason='Interval prefix resource limit')
        fm, fr, margins = forward_point_ideal(x, max(context['indices'])+1)
        selected = np.array([2*k+a for k in context['indices'] for a in (0, 1)])
        exact_y = [v for pair in context['y'] for v in pair]
        ym = np.array([float(v) for v in exact_y])
        yr = np.array([np.nextafter(float(abs(v-F.from_float(float(m)))), np.inf)
                       if v != F.from_float(float(m)) else 0. for v, m in zip(exact_y, ym)])
        dm, dr = msub(fm[selected], fr[selected], ym, yr)
        upper = ihi(abs(dm), dr)
        lower = np.maximum(0., ilo(abs(dm), dr))
        if not np.isfinite(upper).all() or not np.isfinite(lower).all():
            return dict(status='inconclusive', reason='Nonfinite interval result')
        high, low = float(np.max(upper)), float(np.max(lower))
        status = ('proved_compatible' if F.from_float(high) <= context['eta'] else
                  'proved_incompatible' if F.from_float(low) > context['eta'] else 'inconclusive')
        return dict(status=status, method='ideal_clock_interval_point',
                    grid=GRID, all_supplied_samples=True, margins=margins,
                    residual_upper=high, residual_lower=low,
                    arithmetic_assumptions='ivx A-fp and A-libm; exact rational time and data enclosures')
    except MarginError as exc:
        return dict(status='inconclusive', method='ideal_clock_interval_point', reason=str(exc))
    except (ValueError, OverflowError, FloatingPointError) as exc:
        return dict(status='inconclusive', method='ideal_clock_interval_point', reason=str(exc))


def global_decision18(observations, *, eta, candidate, tolerance,
                      sample_indices=None, exterior_sample_indices=None, grid=GRID,
                      timeout_ms=5000, memory_mb=512, hard_wall_seconds=10,
                      exact_compatibility_fallback=True):
    """Prove a delivered candidate globally accurate, or return unresolved.

    ``solved`` requires full-record candidate compatibility and full-prior
    exterior exclusion. A nonempty exterior is NOT an impossibility proof.
    Each exact backend invocation has its own explicit time/memory budget;
    at most two invocations occur. Compilation is separately measured by the
    caller. No imported backend result or caller compatibility token is accepted.
    """
    for name, value in (('timeout_ms', timeout_ms), ('memory_mb', memory_mb),
                        ('hard_wall_seconds', hard_wall_seconds)):
        if type(value) is not int or value <= 0:
            raise ValueError(name+' must be a positive integer')
    if hard_wall_seconds > 60:
        raise ValueError('hard_wall_seconds must not exceed the exact backend limit of 60')
    if type(exact_compatibility_fallback) is not bool:
        raise TypeError('exact_compatibility_fallback must be Boolean')
    context = _inputs(observations, eta, candidate, tolerance, sample_indices,
                      exterior_sample_indices, grid)
    controls = dict(timeout_ms=timeout_ms, memory_mb=memory_mb, hard_wall_seconds=hard_wall_seconds)
    float_parameters = [float(v) for v in context['candidate']]
    exact_float_output = all(F.from_float(v) == q for v, q in
                             zip(float_parameters, context['candidate']))
    result = dict(status='unresolved', model=MODEL, grid=GRID,
                  input_sha256=context['input_sha256'], input_binding=context['binding'],
                  source_hashes=_source_hashes(),
                  parameters=float_parameters if exact_float_output else None,
                  parameter_interpretation='Exact rationals in input_binding define the delivered native vector',
                  full_original_prior=True, local_truth_box_used=False,
                  physical_unknowns_in_competitor=18, global_accuracy_proved=False,
                  original_domain_inconsistency_proved=False,
                  accuracy_impossible_proved=False, backend_invocations=0,
                  backend_controls=controls)
    compatibility = _interval_candidate(context)
    result['candidate_compatibility'] = compatibility
    if compatibility['status'] == 'proved_incompatible':
        return dict(result, stage='candidate_compatibility', reason='Candidate misses the declared full-record allowance')
    if compatibility['status'] != 'proved_compatible' and exact_compatibility_fallback:
        query = _query(context, candidate_only=True)
        decision = backend.solve_smt2(query['smt2'], logic='QF_NRA', model_names=(), **controls)
        result['backend_invocations'] += 1
        compatibility = dict(status='proved_compatible' if decision['status'] == 'sat' else
                             'proved_incompatible' if decision['status'] == 'unsat' else 'inconclusive',
                             method='trusted_exact_fixed_candidate', decision=decision,
                             query_sha256=query['query_sha256'], all_supplied_samples=True,
                             grid=GRID, independent_certificate=False)
        result['candidate_compatibility'] = compatibility
    if compatibility['status'] != 'proved_compatible':
        return dict(result, stage='candidate_compatibility', reason='Full-record candidate compatibility not proved')

    # Prior containment has a direct rational proof and needs no optical solve.
    prior_contained = all(x-tau <= F(*row['native_interval'][0]) and
                          x+tau >= F(*row['native_interval'][1])
                          for x, tau, row in zip(context['candidate'], context['tolerance'],
                                                context['prior']['coordinates']))
    if prior_contained:
        result.update(status='solved', global_accuracy_proved=True,
                      full_prior_exterior=dict(status='unsat', method='exact_native_prior_containment',
                          independent_of_optical_data=True, active_exterior_sides=[]),
                      evidence='Compatible candidate plus exact whole-prior containment in native tolerances')
        return result
    query = _query(context)
    decision = backend.solve_smt2(query['smt2'], logic='QF_NRA',
                                 model_names=query['model_names'], **controls)
    result['backend_invocations'] += 1
    result['full_prior_exterior'] = dict(decision, query_sha256=query['query_sha256'],
        sample_indices=query['sample_indices'], active_exterior_sides=query['active_exterior_sides'],
        full_record_query=set(context['exterior']) == set(context['indices']),
        subset_unsat_suffices=True, sat_subset_is_not_full_record_witness=True,
        independent_certificate=False)
    if decision['status'] == 'unsat':
        result.update(status='solved', global_accuracy_proved=True,
                      evidence='Full-record compatible candidate and trusted exact UNSAT for original-prior exterior')
    else:
        result.update(stage='global_exterior', reason='Original-prior exterior has not been excluded')
    return result
