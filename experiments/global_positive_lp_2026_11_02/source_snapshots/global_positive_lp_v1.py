"""Build-only full-prior, all-observation polynomial LP orchestration.

No numerical optimizer is imported or invoked here.  The six components, when
available, are a projection of an authenticated COMPLETE original-prior cover;
they are not fitted boxes.  Otherwise one original-prior component is retained.
Every component keeps all eighteen physical coordinates and every observation.

This module constructs necessary outer relaxations.  It does not establish a
physical feasible point, a requested accuracy, or that the relaxations are
strong enough.  An eventual consumer must verify duals with ``poly_dual``, map
normalized bounds back through the exact centers/scales, and take the union of
ALL components before making any global accuracy statement.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

import numpy as np

from .exact_prior import NATIVE_NAMES, TRANSFORMED_NAMES, transformed_prior
from .poly_dual import exact_rational
from .recoverability_prior_cuts import prepare_necessary_speed_cuts
from .reduced_transfer_graph import build_reduced_transfer_graph
from .polynomial_lp import build_relaxation
from .optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from .validated_arithmetic import DyadicContext


SCHEMA = 'global_positive_lp_build.v1'
ROOT = Path(__file__).resolve().parents[1]
_CONSTRUCTOR = object()
_SOURCE_NAMES = (
    'global_positive_lp.py', 'reduced_transfer_graph.py', 'algebraic_graph.py',
    'polynomial_lp.py', 'poly_dual.py', 'recoverability_prior_cuts.py',
    'global_cover_bound.py', 'exact_prior.py', 'exact_native_accuracy.py',
    'validated_arithmetic.py', 'optical_margin_sharpening_2026_09_27.py', 'model.py')


def _pair(q):
    q = F(q)
    return [q.numerator, q.denominator]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _sources():
    return {'risley_lattice/' + name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in _SOURCE_NAMES}


def _bits(bits):
    if type(bits) is not int or not 64 <= bits <= 512:
        raise ValueError('Precision must be an integer from 64 through 512 bits')
    return bits


def _record(observations, eta):
    raw = np.asarray(observations, dtype=object)
    if raw.shape != (200, 2):
        raise ValueError('This build requires all 200 two-axis observations')
    y = tuple(tuple(exact_rational(v) for v in row) for row in raw)
    allowance = exact_rational(eta)
    if allowance < 0:
        raise ValueError('Noise allowance must be nonnegative')
    return y, allowance


def _turn_scale(index):
    if index < 3:
        return F(1, 40)
    if index < 6 or index in (14, 15):
        return F(1, 360)
    if index < 9:
        return F(1, 720)
    return None


def transformed_outer_interval(index, lower, upper, *, precision_bits=128):
    """Outward rational enclosure of the monotone native coordinate chart."""
    _bits(precision_bits)
    if type(index) is not int or not 0 <= index < 18:
        raise ValueError('Physical coordinate index required')
    lower, upper = exact_rational(lower), exact_rational(upper)
    prior = transformed_prior()[index]
    if not prior.native_lower <= lower <= upper <= prior.native_upper:
        raise ValueError('Native endpoints must lie in the original prior')
    scale = _turn_scale(index)
    if scale is None:
        return lower, upper
    context = DyadicContext(precision_bits)
    result = []
    for endpoint in (lower, upper):
        sine, cosine = context.sincos_turns(endpoint*scale)
        if cosine.lower <= 0:
            raise ArithmeticError('Nonpositive tangent denominator')
        result.append(sine/cosine)
    return result[0].lower, result[1].upper


def _atan_interval(value, context):
    """Alternating atan series with an explicit rational remainder bound."""
    value = exact_rational(value)
    if abs(value) > F(2, 3):
        raise ValueError('Native inverse chart requires |x| <= 2/3')
    if value < 0:
        return -_atan_interval(-value, context)
    if value == 0:
        return context.interval(0)
    x, square = context.interval(value), context.interval(value*value)
    total, power, exact_power, j = context.interval(0), x, value, 0
    while True:
        total += ((-1)**j)*power/(2*j+1)
        j += 1
        power *= square
        exact_power *= value*value
        omitted = exact_power/(2*j+1)
        if omitted <= context.quantum:
            remainder = context.interval(-omitted, 0) if j % 2 else context.interval(0, omitted)
            return total + remainder


def native_outer_interval(index, lower, upper, *, precision_bits=128):
    """Map an established transformed bound back to native units, outward.

    The input is a bound, not an authenticated proof.  Intersecting with the
    original native prior is valid only because the intended points obey it.
    None means the supplied transformed interval misses that prior.
    """
    _bits(precision_bits)
    if type(index) is not int or not 0 <= index < 18:
        raise ValueError('Physical coordinate index required')
    lower, upper = exact_rational(lower), exact_rational(upper)
    if lower > upper:
        raise ValueError('Reversed transformed endpoints')
    prior = transformed_prior()[index]
    cap_lo, cap_hi = transformed_outer_interval(index, prior.native_lower, prior.native_upper,
                                               precision_bits=precision_bits)
    lower, upper = max(lower, cap_lo), min(upper, cap_hi)
    if lower > upper:
        return None
    scale = _turn_scale(index)
    if scale is not None:
        context = DyadicContext(precision_bits)
        multiplier = F(1, 2)/scale
        lo = (_atan_interval(lower, context)*multiplier/context.pi()).lower
        hi = (_atan_interval(upper, context)*multiplier/context.pi()).upper
    else:
        lo, hi = lower, upper
    lo, hi = max(lo, prior.native_lower), min(hi, prior.native_upper)
    return None if lo > hi else (lo, hi)


def normalized_native_interval(lp, index, lower, upper, *, precision_bits=128):
    """Convert separately verified normalized objective bounds to native units."""
    if tuple(lp.names[:18]) != TRANSFORMED_NAMES or lp.original_variable_count < 18:
        raise ValueError('Expected the unchanged full eighteen-coordinate LP')
    lower, upper = exact_rational(lower), exact_rational(upper)
    if lower > upper or lp.scales[index] <= 0:
        raise ValueError('Ordered bounds and positive normalization required')
    return native_outer_interval(index, lp.centers[index]+lp.scales[index]*lower,
                                 lp.centers[index]+lp.scales[index]*upper,
                                 precision_bits=precision_bits)


def lp_fingerprint(lp):
    """Hash exact coefficients, boxes, names, products and normalization."""
    digest = hashlib.sha256()
    def put(item):
        digest.update(_json(item).encode()); digest.update(b'\n')
    put(dict(schema='exact_polynomial_lp_binding.v1', names=lp.names,
             original_variables=lp.original_variable_count,
             omitted_nonzero_guards=lp.omitted_nonzero_guards,
             relaxed_strict_guards=lp.relaxed_strict_guards))
    put([[_pair(a), _pair(b)] for a,b in lp.bounds])
    put(list(map(_pair, lp.centers))); put(list(map(_pair, lp.scales)))
    put([[i,j,w] for (i,j),w in sorted(lp.products.items())])
    for kind, rows, rhs in (('eq',lp.eq_rows,lp.eq_rhs), ('ub',lp.ub_rows,lp.ub_rhs)):
        put([kind,len(rows)])
        for row, right in zip(rows,rhs):
            put([[[j,_pair(v)] for j,v in sorted(row.items())],_pair(right)])
    return digest.hexdigest()


@dataclass(frozen=True, init=False)
class PreparedGlobalLP:
    """Freshly authenticated in-process plan, never imported proof JSON."""
    _payload_json: str

    def __init__(self, payload, *, _authorization=None):
        if _authorization is not _CONSTRUCTOR:
            raise TypeError('Use prepare_global_positive_lp; imported plans are not authenticated')
        object.__setattr__(self, '_payload_json', _json(payload))

    @property
    def inspection(self):
        return json.loads(self._payload_json)

    @property
    def component_count(self):
        return len(self.inspection['components'])

    def build_component(self, component_index, *, append_minors=False):
        """Construct one necessary LP; never optimize or choose a component."""
        if append_minors:
            raise NotImplementedError('Shared-factor closure must first be integrated and audited')
        payload = self.inspection
        if type(component_index) is not int or not 0 <= component_index < len(payload['components']):
            raise ValueError('Component index outside the complete cover')
        if _sources() != payload['source_hashes']:
            raise ValueError('A bound/compiler source changed after preparation')
        component = payload['components'][component_index]
        y = np.asarray([[F(*v) for v in row] for row in payload['input']['observations_exact']], dtype=object)
        eta = F(*payload['input']['eta_exact'])
        graph = build_reduced_transfer_graph(200)
        bounds = graph.tightened_bounds(y, eta)
        for j, pair in enumerate(component['transformed_outer_bounds_exact']):
            lo, hi = map(lambda v:F(*v), pair)
            old_lo, old_hi = bounds[j]
            bounds[j] = max(old_lo,lo), min(old_hi,hi)
        overlay = build_outer_margin_overlay(graph, bounds)
        if overlay['status'] != 'ready':
            raise ArithmeticError('Full-prior margin overlay is not ready: '+str(overlay.get('reason',overlay['status'])))
        bounds = overlay['bounds']
        # Exact observations may fix an output coordinate. Keep a positive
        # normalization width while the original two exact data rows retain
        # the equality. The padding enlarges a box; it imposes no assumption.
        padded = []
        for j,(lo,hi) in tuple(bounds.items()):
            if lo == hi:
                radius = F(1,1 << payload['precision_bits'])
                bounds[j] = lo-radius,hi+radius
                padded.append(j)
        data = graph.observation_constraints(y, eta)
        lp = build_relaxation(graph, bounds, tuple(data)+overlay['extra_constraints'])
        audit = dict(schema=SCHEMA, status='BUILT_NOT_SOLVED',
            input_sha256=payload['input_sha256'], plan_sha256=_digest(payload),
            source_hashes=payload['source_hashes'], component_index=component_index,
            components_required_for_global_conclusion=len(payload['components']),
            component=component, graph=graph.statistics(), lp=lp.statistics(),
            lp_sha256=lp_fingerprint(lp), explicit_observation_rows=len(data),
            observations_included=200, observed_scalar_coordinates=400,
            margin_overlay_constraints=len(overlay['extra_constraints']),
            singleton_normalization_padding_indices=padded,
            margin_overlay_scope=overlay['scope'],
            original_full_prior_preserved_by_complete_union=True,
            candidate_or_truth_read=False, calibrated_coordinates=[],
            physical_parameters_fixed=0, numerical_optimizer_calls=0, smt_calls=0,
            physical_feasibility_proved=False, requested_accuracy_proved=False,
            all_original_graph_constraints_retained=True,
            original_angular_prior_enclosed_outward=True,
            normalization='x_j = centers[j] + scales[j] * z_j; exact rational')
        return graph, lp, audit


def prepare_global_positive_lp(observations, *, eta, model='independent_axis',
                               grid='ideal_k_over_20', precision_bits=128):
    """Authenticate observations/cover and describe the entire LP decomposition."""
    _bits(precision_bits)
    if model != 'independent_axis' or grid != 'ideal_k_over_20':
        raise ValueError('Only the independent-axis exact k/20 model is supported')
    y, allowance = _record(observations, eta)
    cuts = prepare_necessary_speed_cuts(y, eta=allowance, model=model, grid=grid).evidence
    priors = transformed_prior()
    original = [transformed_outer_interval(j,p.native_lower,p.native_upper,precision_bits=precision_bits)
                for j,p in enumerate(priors)]
    components = []
    assignments = cuts['joint_assignments'] if cuts['status'] == 'APPLIED' else [None]
    for number, assignment in enumerate(assignments):
        bounds = list(original)
        native = [(p.native_lower,p.native_upper) for p in priors]
        bands = []
        if assignment is not None:
            for j,band_id in enumerate(assignment['band_ids']):
                band = cuts['bands'][j][band_id]
                bounds[j] = (max(bounds[j][0],F(*band['encoded_h_lower_exact'])),
                             min(bounds[j][1],F(*band['encoded_h_upper_exact'])))
                native[j] = F(*band['native_lower_exact']),F(*band['native_upper_exact'])
                if band['wedge_sign'] == 1:
                    bounds[3+j] = F(0),bounds[3+j][1]
                    native[3+j] = F(0),native[3+j][1]
                else:
                    bounds[3+j] = bounds[3+j][0],F(0)
                    native[3+j] = native[3+j][0],F(0)
                bands.append(dict(band))
        if any(lo>=hi for lo,hi in bounds):
            raise ValueError('A projected component is empty or fixes a physical coordinate')
        components.append(dict(index=number,
            retained_labels=assignment['retained_labels'] if assignment is not None else None,
            band_ids=assignment['band_ids'] if assignment is not None else None,
            bands=bands, native_outer_bounds_exact=[list(map(_pair,p)) for p in native],
            transformed_outer_bounds_exact=[list(map(_pair,p)) for p in bounds],
            closed_zero_wedge_boundary_preserved=True))
    binding = dict(model=model, grid=grid, observations_exact=[list(map(_pair,row)) for row in y],
                   eta_exact=_pair(allowance), sample_indices=list(range(200)))
    payload = dict(schema=SCHEMA, status='PREPARED_NOT_SOLVED', input=binding,
        input_sha256=_digest(binding), precision_bits=precision_bits,
        source_hashes=_sources(), native_names=list(NATIVE_NAMES), transformed_names=list(TRANSFORMED_NAMES),
        prior_profile='original_binary64', original_unknown_coordinates=18,
        original_native_lower_exact=[_pair(p.native_lower) for p in priors],
        original_native_upper_exact=[_pair(p.native_upper) for p in priors],
        cover_evidence=cuts, components=components, all_components_required=True,
        original_full_prior_preserved_by_complete_union=True,
        additional_prior_assumptions=False, observations_included=200,
        physical_feasibility_proved=False, requested_accuracy_proved=False,
        candidate_or_truth_read=False, numerical_optimizer_calls=0, smt_calls=0)
    return PreparedGlobalLP(payload, _authorization=_CONSTRUCTOR)
