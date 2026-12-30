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
from .recoverability_prior_cuts import prepare_necessary_speed_cuts, RECORD as COVER_RECORD
from .global_cover_bound import completed_cover_bound
from .recoverability_label_hulls import project_assignment_hulls
from .reduced_transfer_graph import build_reduced_transfer_graph
from .polynomial_lp import build_relaxation
from .optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from .rotor_taylor_overlay import add_rotor_taylor_overlay
from .shared_factor_minors import add_shared_factor_minors
from .validated_arithmetic import DyadicContext


SCHEMA = 'global_positive_lp_build.v1'
ROOT = Path(__file__).resolve().parents[1]
_CONSTRUCTOR = object()
_SOURCE_NAMES = (
    'global_positive_lp.py', 'reduced_transfer_graph.py', 'algebraic_graph.py',
    'polynomial_lp.py', 'poly_dual.py', 'recoverability_prior_cuts.py',
    'global_cover_bound.py', 'exact_prior.py', 'exact_native_accuracy.py',
    'validated_arithmetic.py', 'optical_margin_sharpening_2026_09_27.py',
    'rotor_taylor_overlay.py', 'shared_factor_minors.py',
    'recoverability_label_hulls.py', 'model.py')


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
    if type(index) is not int or not 0 <= index < 18:
        raise ValueError('Physical coordinate index required')
    if tuple(lp.names[:18]) != TRANSFORMED_NAMES or lp.original_variable_count < 18:
        raise ValueError('Expected the unchanged full eighteen-coordinate LP')
    lower, upper = exact_rational(lower), exact_rational(upper)
    if lower > upper or lp.scales[index] <= 0:
        raise ValueError('Ordered bounds and positive normalization required')
    return native_outer_interval(index, lp.centers[index]+lp.scales[index]*lower,
                                 lp.centers[index]+lp.scales[index]*upper,
                                 precision_bits=precision_bits)


def _component_helper_bounds(graph,bounds):
    """Exact elementary interval consequences of the authenticated base graph.

    This is called only after build_outer_margin_overlay has authenticated all
    original equations.  It uses component intervals, never point estimates.
    Every intersection therefore still encloses every physical point in that
    component.  Division occurs only across strictly positive denominators.
    """
    box = dict(bounds)
    index = {name:j for j,name in enumerate(graph.variable_names)}
    changed = []
    context = DyadicContext(160)
    def mul(left,right):
        corners = [a*b for a in left for b in right]
        return min(corners),max(corners)
    def square(pair):
        lo,hi = pair
        return (F(0) if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
    def cap(name,pair,identity):
        j = index[name];old = box[j]
        new = max(old[0],pair[0]),min(old[1],pair[1])
        if new[0]>new[1]:
            raise ArithmeticError('An exact component helper bound is empty: '+name)
        box[j] = new
        if new != old:
            changed.append(dict(name=name,index=j,identity=identity,
                previous_exact=list(map(_pair,old)),derived_exact=list(map(_pair,pair)),
                intersection_exact=list(map(_pair,new))))
        return new
    for i in range(3):
        h,a,p,n = [box[index[name]] for name in (f'h{i+1}',f'a{i+1}',f'p{i+1}',f'n{i+1}')]
        hh = cap(f'h2_{i}',square(h),'h2=h*h')
        pp = cap(f'p2_{i}',square(p),'p2=p*p')
        aa = cap(f'a2_{i}',square(a),'a2=a*a')
        nn = square(n)
        kappa = cap(f'kappa_{i}',(nn[0]-1,nn[1]-1),'kappa=n*n-1')
        cap(f'rho_{i}',mul((1+aa[0],1+aa[1]),kappa),'rho=(1+a2)*kappa')
        cap(f'cstep_{i}',((1-hh[1])/(1+hh[1]),(1-hh[0])/(1+hh[0])),
            'cstep=(1-h2)/(1+h2), decreasing in h2')
        if max(map(abs,h))>=1 or max(map(abs,p))>=1:
            raise ValueError('Monotone half-angle chart requires absolute coordinate below one')
        sine_h = tuple(2*x/(1+x*x) for x in h)
        cap(f'sstep_{i}',sine_h,'sstep=2*h/(1+h*h), increasing for |h|<1')
        cosine_p = ((1-pp[1])/(1+pp[1]),(1-pp[0])/(1+pp[0]))
        sine_p = tuple(2*x/(1+x*x) for x in p)
        cap(f'U_{i}_0',mul(a,cosine_p),'U0=a*(1-p*p)/(1+p*p)')
        cap(f'W_{i}_0',mul(a,sine_p),'W0=a*2*p/(1+p*p)')
    for axis in range(2):
        beam = box[14+axis]
        squared = square(beam)
        norm = context.interval(1+squared[0],1+squared[1]).sqrt()
        cap(f'beam_norm_{axis}',(norm.lower,norm.upper),'beam_norm=sqrt(1+beam*beam)')
        endpoints = [context.interval(b)/context.interval(1+b*b).sqrt() for b in beam]
        cap(f'beam_X_{axis}',(endpoints[0].lower,endpoints[1].upper),
            'beam_X=beam/sqrt(1+beam*beam), increasing')
    return box,dict(changed_bounds=changed,changed_count=len(changed),
        exact_rational_operations=True,root_precision_bits=160,
        original_component_preserved=True,physical_parameters_fixed=0,
        candidate_or_truth_used=False,optical_state_evaluations=0)


def lp_fingerprint(lp):
    """Hash exact coefficients, boxes, names, products and normalization."""
    if (len(lp.eq_rows) != len(lp.eq_rhs) or len(lp.ub_rows) != len(lp.ub_rhs)
            or len(lp.names) != len(lp.bounds)
            or len(lp.centers) != lp.original_variable_count
            or len(lp.scales) != lp.original_variable_count):
        raise ValueError('LP dimensions or row/right-hand-side counts differ')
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

    def build_component(self, component_index, *, with_temporal=True, append_minors=True):
        """Construct one necessary LP; never optimize or choose a component."""
        if type(with_temporal) is not bool or type(append_minors) is not bool:
            raise ValueError('Overlay choices must be explicit booleans')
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
        bounds,helper_audit = _component_helper_bounds(graph,bounds)
        # Exact observations may fix an output coordinate. Keep a positive
        # normalization width while the original two exact data rows retain
        # the equality. The padding enlarges a box; it imposes no assumption.
        padded = []
        for j,(lo,hi) in tuple(bounds.items()):
            if lo == hi:
                radius = F(1,1 << payload['precision_bits'])
                bounds[j] = lo-radius,hi+radius
                padded.append(j)
        temporal = dict(applied=False, reason='explicitly_disabled')
        if with_temporal:
            # A full-prior fallback may be too wide for this fixed-degree
            # majorant. Retain its complete base LP instead of dropping it,
            # subdividing it, or silently assuming a narrower speed range.
            eligible = all((bounds[j][1]-bounds[j][0])/2*F(2*199+19,20) < 1
                           for j in range(3))
            if eligible:
                extended = add_rotor_taylor_overlay(graph,bounds,degree=18,bits=160)
                bounds = extended['bounds']
                temporal = dict(applied=True, degree=18, precision_bits=160,
                    added_variables=extended['added_variables'],
                    added_equalities=extended['added_equalities'],
                    added_inequalities=extended['added_inequalities'],
                    original_rotor_port_bounds_tightened=extended.get('original_rotor_port_bounds_tightened',0),
                    components=[{key: _pair(value) if isinstance(value,F) else value
                                 for key,value in row.items()} for row in extended['components']],
                    all_original_constraints_retained=extended['all_original_constraints_retained'])
            else:
                temporal = dict(applied=False, reason='fixed_degree_majorant_does_not_cover_whole_component',
                                entire_component_retained_in_base_lp=True)
        data = graph.observation_constraints(y, eta)
        lp = build_relaxation(graph, bounds, tuple(data)+overlay['extra_constraints'])
        minors = dict(applied=False,reason='explicitly_disabled')
        if append_minors:
            # Fixed structural policy: physical glass, distance, gap, and the
            # three shared material n_i^2-1 coordinates. Product relationships
            # are authenticated from lp.products by the closure module.
            indices = {name:j for j,name in enumerate(graph.variable_names)}
            factors = (9,10,11,12,13) + tuple(indices[f'kappa_{i}'] for i in range(3))
            proof = add_shared_factor_minors(lp,factors=factors,anchors_per_factor=3)
            minors = dict(applied=True,certificate=proof,
                added_variables=proof['added_variables'],added_equalities=proof['added_equalities'],
                added_inequalities=proof['added_inequalities'])
        if _sources() != payload['source_hashes']:
            raise ValueError('A bound/compiler source changed during construction')
        audit = dict(schema=SCHEMA, construction_revision=5,status='BUILT_NOT_SOLVED',
            input_sha256=payload['input_sha256'], plan_sha256=_digest(payload),
            source_hashes=payload['source_hashes'], component_index=component_index,
            components_required_for_global_conclusion=len(payload['components']),
            component=component, graph=graph.statistics(), lp=lp.statistics(),
            lp_sha256=lp_fingerprint(lp), explicit_observation_rows=len(data),
            observations_included=200, observed_scalar_coordinates=400,
            margin_overlay_constraints=len(overlay['extra_constraints']),
            component_helper_propagation=helper_audit,
            temporal_overlay=temporal,
            shared_factor_minors=minors,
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
    binding = dict(model=model, grid=grid, observations_exact=[list(map(_pair,row)) for row in y],
                   eta_exact=_pair(allowance), sample_indices=list(range(200)))
    prepared_cuts = prepare_necessary_speed_cuts(y, eta=allowance, model=model, grid=grid)
    cuts = prepared_cuts.evidence
    if cuts.get('input_binding') != binding or cuts.get('input_sha256') != _digest(binding):
        raise ValueError('Complete-cover projection is bound to different inputs')
    if cuts['status'] == 'APPLIED':
        flags = ('every_retained_label_projected','closed_native_grid_cells_preserved',
                 'physical_prism_order_preserved','constraints_are_necessary_data_consequences',
                 'original_full_prior_preserved','projection_and_tangent_endpoints_freshly_checked')
        assignments = cuts.get('joint_assignments',())
        identifiers = [tuple(row['band_ids']) for row in assignments]
        if (any(cuts.get(flag) is not True for flag in flags)
                or cuts.get('added_prior_assumptions') is not False
                or cuts.get('candidate_or_truth_input_used') is not False
                or len(assignments) != cuts.get('joint_assignment_count')
                or len(assignments) != 6 or len(set(identifiers)) != len(identifiers)
                or any(len(ids)!=3 or any(type(v) is not int or not 0<=v<len(cuts['bands'][j])
                                         for j,v in enumerate(ids)) for ids in identifiers)
                or cuts.get('retained_labels_projected') != 432554
                or sum(row['retained_labels'] for row in assignments) != 432554
                or any(type(row['retained_labels']) is not int or row['retained_labels'] <= 0
                       for row in assignments)):
            raise ValueError('Complete-cover projection lost its authenticated coverage obligations')
    assignment_hulls = project_assignment_hulls(prepared_cuts)
    if (assignment_hulls.get('input_binding') != binding
            or assignment_hulls.get('input_sha256') != _digest(binding)):
        raise ValueError('Assignment hulls are bound to different inputs')
    if cuts['status'] == 'APPLIED' and (assignment_hulls['status'] != 'APPLIED'
            or not assignment_hulls['all_labels_covered_exactly_once']
            or assignment_hulls['retained_labels_projected'] != 432554):
        raise ValueError('Complete perassignment hulls are unavailable')
    priors = transformed_prior()
    native_envelope = [(p.native_lower,p.native_upper) for p in priors]
    cover_hull = dict(status='NOT_APPLICABLE',reason='no_applicable_complete_cover')
    if cuts['status'] == 'APPLIED':
        # The established API consumes the registered binary64 record.  Its
        # hull also covers current exact-rational inputs by the freshly proved
        # triangle-inequality transfer already recorded in cuts['transfer'].
        wire = COVER_RECORD.read_bytes()
        if hashlib.sha256(wire).hexdigest() != cuts['transfer']['reference_record_sha256']:
            raise ValueError('Changed reference observation record')
        reference = json.loads(wire)
        cover_hull = completed_cover_bound(reference['positions'],eta=F(reference['eta']))
        if cover_hull['status'] != 'CERTIFIED_GLOBAL_ERROR_BOUND':
            raise ValueError('Authenticated complete-cover hull is unavailable')
        certified = cover_hull['bound']
        if (certified['unknown_coordinates'] != 18 or not certified['all_compatible_systems_enclosed']
                or not certified['original_prior_preserved']):
            raise ValueError('Complete-cover hull has the wrong proof scope')
        native_envelope = list(zip(map(lambda v:F(*v),certified['envelope_lower_exact']),
                                   map(lambda v:F(*v),certified['envelope_upper_exact'])))
    original = [transformed_outer_interval(j,lo,hi,precision_bits=precision_bits)
                for j,(lo,hi) in enumerate(native_envelope)]
    components = []
    assignments = cuts['joint_assignments'] if cuts['status'] == 'APPLIED' else [None]
    for number, assignment in enumerate(assignments):
        bounds = list(original)
        native = list(native_envelope)
        bands = []
        if assignment is not None:
            hull = assignment_hulls['assignments'][number]
            if hull['band_ids'] != assignment['band_ids'] or hull['retained_labels'] != assignment['retained_labels']:
                raise ValueError('Perassignment hull and speed projection differ')
            for j,band_id in enumerate(assignment['band_ids']):
                band = cuts['bands'][j][band_id]
                bounds[j] = (max(bounds[j][0],F(*band['encoded_h_lower_exact'])),
                             min(bounds[j][1],F(*band['encoded_h_upper_exact'])))
                native[j] = (max(native[j][0],F(*band['native_lower_exact'])),
                             min(native[j][1],F(*band['native_upper_exact'])))
                if band['wedge_sign'] == 1:
                    bounds[3+j] = max(F(0),bounds[3+j][0]),bounds[3+j][1]
                    native[3+j] = max(F(0),native[3+j][0]),native[3+j][1]
                else:
                    bounds[3+j] = bounds[3+j][0],min(F(0),bounds[3+j][1])
                    native[3+j] = native[3+j][0],min(F(0),native[3+j][1])
                bands.append(dict(band))
            for first,key in ((3,'native_wedge_bounds_exact'),(6,'native_phase_bounds_exact')):
                for offset,pair in enumerate(hull[key]):
                    j = first+offset
                    lo,hi = map(lambda v:F(*v),pair)
                    native[j] = max(native[j][0],lo),min(native[j][1],hi)
                    derived = transformed_outer_interval(j,*native[j],precision_bits=precision_bits)
                    bounds[j] = max(bounds[j][0],derived[0]),min(bounds[j][1],derived[1])
        if any(lo>=hi for lo,hi in bounds):
            raise ValueError('A projected component is empty or fixes a physical coordinate')
        components.append(dict(index=number,
            retained_labels=assignment['retained_labels'] if assignment is not None else None,
            band_ids=assignment['band_ids'] if assignment is not None else None,
            bands=bands, native_outer_bounds_exact=[list(map(_pair,p)) for p in native],
            transformed_outer_bounds_exact=[list(map(_pair,p)) for p in bounds],
            closed_zero_wedge_boundary_preserved=all(lo<=0<=hi for lo,hi in bounds[3:6]),
            zero_wedge_removed_only_by_authenticated_amplitude_bounds=assignment is not None))
    payload = dict(schema=SCHEMA, construction_revision=5,status='PREPARED_NOT_SOLVED', input=binding,
        input_sha256=_digest(binding), precision_bits=precision_bits,
        source_hashes=_sources(), native_names=list(NATIVE_NAMES), transformed_names=list(TRANSFORMED_NAMES),
        prior_profile='original_binary64', original_unknown_coordinates=18,
        original_native_lower_exact=[_pair(p.native_lower) for p in priors],
        original_native_upper_exact=[_pair(p.native_upper) for p in priors],
        cover_evidence=cuts, native_cover_envelope=cover_hull,
        assignment_hulls=assignment_hulls,
        native_cover_envelope_transfer=cuts.get('transfer'),
        components=components, all_components_required=True,
        original_full_prior_preserved_by_complete_union=True,
        additional_prior_assumptions=False, observations_included=200,
        physical_feasibility_proved=False, requested_accuracy_proved=False,
        candidate_or_truth_read=False, numerical_optimizer_calls=0, smt_calls=0)
    return PreparedGlobalLP(payload, _authorization=_CONSTRUCTOR)
