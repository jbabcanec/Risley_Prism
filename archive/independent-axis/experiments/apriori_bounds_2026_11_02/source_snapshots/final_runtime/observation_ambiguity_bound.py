"""Observation-only sufficient obstruction from an exact nonconstant family.

The record determines an explicit radical/rotation expression, not a numerical
fit. If its native charts lie in the ORIGINAL prior, exact independent-axis
Snell algebra makes it a physical one-active-prism template. Two inactive
prisms have entirely invisible speeds/phases. A freshly evaluated upper bound
on the template's full-record residual therefore gives a closed ray of noise
allowances at which .001 recovery is impossible.

This is a NO-only bound. Failure of a chart check, arithmetic enclosure, or
noise comparison proves nothing about recoverability. No positive recovery,
inverse optimization, general 18-parameter forward-model call, or SMT decision
is performed. The specialized exact Snell template is explicitly evaluated.
Witness restrictions are not assumptions or calibration of the unknown truth.

On the physical template, X=U(nQ-E), Z=nU^2+QE, X^2+Z^2=r^2,
and nZ-r=E(nQ-E)>0. Thus rho(X/Z)=U/sqrt(r) on its required physical
inverse branch. Arbitrary observations need not satisfy that inverse branch:
they only specify a template whose prior, guards, and entire residual are
freshly checked. No exact-family identity is assumed about the input data.
"""
from fractions import Fraction as F
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path

from .exact_prior import CAPS, transformed_prior
from .validated_arithmetic import DyadicContext


MODEL = 'independent_axis'
GRID = 'ideal_k_over_20'
SCHEMA = 'observation_only_one_active_ambiguity_bound.v1'
INDEX = F(3, 2)
DISTANCE = F(200)
FREE_COORDINATES = (0, 1, 6, 7, 9, 10, 13)


def _q(value, name):
    if isinstance(value, bool):
        raise ValueError(name+' must be a finite exact or explicitly represented real')
    if isinstance(value, F):
        return value
    if isinstance(value, Integral):
        return F(int(value))
    if isinstance(value, Real):
        converted = float(value)
        if not math.isfinite(converted) or value != converted:
            raise ValueError(name+' is nonfinite or loses precision in binary64 conversion')
        return F.from_float(converted)
    raise ValueError(name+' must be int, Fraction, or an exactly retained finite float')


def _inputs(record, tolerance):
    try:
        rows = tuple(tuple(row) for row in record)
    except TypeError as exc:
        raise ValueError('Expected a record with two coordinates per sample') from exc
    if len(rows) < 2 or any(len(row) != 2 for row in rows):
        raise ValueError('At least two samples with two coordinates each are required')
    y = tuple(tuple(_q(v, 'observation') for v in row) for row in rows)
    if isinstance(tolerance, (F, Real, Integral)):
        tol = (_q(tolerance, 'tolerance'),)*18
    else:
        try:
            tol = tuple(_q(t, 'tolerance') for t in tolerance)
        except TypeError as exc:
            raise ValueError('Tolerance must be a scalar or eighteen positive values') from exc
    if len(tol) != 18 or any(t <= 0 for t in tol):
        raise ValueError('Tolerance must contain eighteen strictly positive values')
    return y, tol


def _pair(q):
    return [q.numerator, q.denominator]


def _interval(value):
    return [_pair(value.lower), _pair(value.upper)]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _sources():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
            ('observation_ambiguity_bound.py', 'validated_arithmetic.py',
             'exact_prior.py', 'fmodel.py')}


def _square(value):
    # Keeping the sign correlation is important near zero rotor components.
    lo, hi = value.lower, value.upper
    lower = F(0) if lo <= 0 <= hi else min(lo*lo, hi*hi)
    return value.context.interval(lower, max(lo*lo, hi*hi))


def _absolute_upper(value):
    return max(abs(value.lower), abs(value.upper))


class _Uncertified(Exception):
    pass


def _positive(value, label, guards):
    guards[label] = _pair(value.lower)
    if value.lower <= 0:
        raise _Uncertified('Strict positive branch not certified: '+label)
    return value


def _cap(context, name):
    # The frozen prior supplies the exact angle and its algebraic root chart.
    cap = CAPS[name]
    sine, cosine = context.sincos_turns(cap.angle_pi_fraction/2)
    if cosine.lower <= 0:
        raise _Uncertified('Positive cosine not certified for prior cap '+name)
    return sine/cosine


def _rho(t, guards, label):
    n = INDEX
    v = n*(1+_square(t)).sqrt()-1
    denominator = _positive((_square(v)+_square(t)).sqrt(), label, guards)
    return t/denominator


def _template_axis(v, w, radial, guards, label):
    q = _positive((1+_square(w)).sqrt(), label+':Q', guards)
    e2 = _positive(radial-INDEX*INDEX*_square(v), label+':E_squared', guards)
    e = e2.sqrt()
    z = _positive(INDEX*_square(v)+q*e, label+':forward_Z', guards)
    _positive(INDEX*q, label+':intersection_D', guards)
    return DISTANCE*v*(INDEX*q-e)/z


def certify_one_active_regime(record, *, tolerance=F(1, 1000), bits=192,
                              model=MODEL, grid=GRID):
    """Return a freshly proved sufficient closed noise ray, or UNRESOLVED.

    All observations enter the residual ceiling. The first two only specify
    a deterministic exact radical/rotation witness. Dyadic enclosures NEVER
    replace that witness with rounded angles or a rounded rotation matrix.
    Precision is fixed and work is linear in sample count at that precision;
    loss of enclosure sharpness returns UNRESOLVED, not a physical verdict.
    """
    if model != MODEL or grid != GRID:
        raise ValueError('Only independent_axis on the exact ideal k/20 clock is supported')
    if type(bits) is not int or not 32 <= bits <= 4096:
        raise ValueError('bits must be an integer from 32 to 4096')
    y, tol = _inputs(record, tolerance)
    prior = transformed_prior(profile='original_binary64')
    floors = tuple((row.native_upper-row.native_lower)/2 if j in FREE_COORDINATES else F(0)
                   for j, row in enumerate(prior))
    binding = dict(model=MODEL, grid=GRID, original_prior_profile='original_binary64',
        observations_exact=[[list(_pair(v)) for v in row] for row in y],
        sample_indices=list(range(len(y))), tolerance_exact=list(map(_pair, tol)))
    result = dict(schema=SCHEMA, status='UNRESOLVED', input_binding=binding,
        input_sha256=_digest(binding), source_hashes=_sources(), bits=bits,
        sample_count=len(y), all_samples_bound_into_input=True,
        all_supplied_samples_used=False, original_full_prior=True,
        unknown_coordinates=18, calibrated_coordinates=[], added_prior_assumptions=False,
        endpoints_are_witnesses_not_prior_restrictions=True,
        candidate_or_truth_input_used=False, analytic_witness_constructed_from_record=True,
        archive_records_read=0, numerical_optimizer_calls=0,
        general_forward_model_calls=0, closed_form_template_coordinate_evaluations=0, solver_calls=0,
        finite_case_campaign=False, positive_recovery_claim=False,
        below_threshold='UNRESOLVED', lower_endpoint_included=True, upper_endpoint=None,
        eta_upper_exact=None, all_physical_guards_certified=False,
        nonrecoverable_for_all_eta_at_or_above_threshold=False,
        coordinate_minimax_lower_bounds_exact=list(map(_pair, floors)),
        separated_native_coordinates=[j for j in FREE_COORDINATES if floors[j] > tol[j]],
        witness=dict(active_physical_prism=3, last_glass_index_exact=_pair(INDEX),
            workpiece_distance_exact=_pair(DISTANCE), zero_native_coordinates=[3,4,14,15,16,17],
            free_native_coordinates=list(FREE_COORDINATES),
            free_coordinate_endpoints_exact={str(j): [_pair(prior[j].native_lower),
                _pair(prior[j].native_upper)] for j in FREE_COORDINATES},
            exact_construction='rho/normalized_dot_det/rotor_recurrence/v1',
            expression_inputs='the exact observations in input_binding; enclosures are not substitute parameters',
            physical_chart_formulas=dict(a3='sign(z0x)*sqrt(q/(1-q))',
                p3='sign(z0x)*z0y/(sqrt(q)+abs(z0x))', h3='S/(1+C)'),
            fixed_normal_entry_interfaces=True),
        theoretical_exact_family_identity='For exact records of this entire admissible one-active family, the exact construction reproduces every sample.',
        computed_zero_threshold_claim=False,
        arithmetic='Exact integer dyadic endpoints; integer-square-root enclosures; rigorous fixed-angle cap enclosures')
    context = DyadicContext(bits)
    guards, caps, chart_checks = {}, {}, {}
    try:
        z = [tuple(_rho(context.interval(v)/DISTANCE, guards, f'rho_{k}_{axis}')
                   for axis, v in enumerate(row)) for k, row in enumerate(y[:2])]
        q = _positive(_square(z[0][0])+_square(z[0][1]), 'anchor_norm_squared', guards)
        q1 = _positive(_square(z[1][0])+_square(z[1][1]), 'second_norm_squared', guards)
        complement = _positive(1-q, 'one_minus_anchor_norm_squared', guards)
        if z[0][0].lower > 0:
            sign = 1
        elif z[0][0].upper < 0:
            sign = -1
        else:
            raise _Uncertified('Anchor x sign is not certified for the original phase chart')
        normalization = _positive((q*q1).sqrt(), 'rotation_normalization', guards)
        c = (z[0][0]*z[1][0]+z[0][1]*z[1][1])/normalization
        s = (z[0][0]*z[1][1]-z[0][1]*z[1][0])/normalization
        a = sign*(q/complement).sqrt()
        p = sign*z[0][1]/_positive(q.sqrt()+sign*z[0][0], 'phase_chart_denominator', guards)
        h = s/_positive(1+c, 'speed_chart_denominator', guards)
        for name, value in (('wedge',a), ('phase_half',p), ('speed_step',h)):
            cap = _cap(context, name)
            caps[name] = dict(algebraic_cap=CAPS[name].validate(), enclosure_exact=_interval(cap))
            chart_checks[name] = dict(chart_enclosure_exact=_interval(value),
                absolute_upper_exact=_pair(_absolute_upper(value)),
                cap_lower_exact=_pair(cap.lower), certified=_absolute_upper(value) <= cap.lower)
            if not chart_checks[name]['certified']:
                raise _Uncertified('Original native prior cap not certified: '+name)
        radial = 1/complement
        root_complement = complement.sqrt()
        u, w = z[0][0]/root_complement, z[0][1]/root_complement
        result['witness'].update(anchor_enclosures_exact=[_interval(u),_interval(w)],
            rotation_enclosures_exact=[_interval(c),_interval(s)],
            radial_norm_squared_enclosure_exact=_interval(radial),
            rotor_norm_identity='U_k^2+W_k^2=q/(1-q); C^2+S^2=1 exactly, not merely interval tests')
        template, upper, worst = [], F(0), [0,0]
        for k, row in enumerate(y):
            points = []
            for axis, first, second in (('x',u,w), ('y',w,u)):
                result['closed_form_template_coordinate_evaluations'] += 1
                points.append(_template_axis(first,second,radial,guards,f'{k}:{axis}'))
            template.append([_interval(point) for point in points])
            for axis, (point, observation) in enumerate(zip(points,row)):
                residual = max(abs(point.lower-observation),abs(point.upper-observation))
                if residual > upper:
                    upper, worst = residual, [k,axis]
            if k+1 < len(y):
                u, w = c*u-s*w, s*u+c*w
        result.update(all_physical_guards_certified=True, all_supplied_samples_used=True,
            eta_upper_exact=_pair(upper),
            worst_residual_coordinate=worst, template_enclosures_exact=template,
            template_enclosures_sha256=_digest(template),
            physical_template_fits_every_sample_for_eta_at_or_above_upper=True)
        if result['separated_native_coordinates']:
            result.update(status='CERTIFIED_AMBIGUITY_REGIME',
                nonrecoverable_for_all_eta_at_or_above_threshold=True,
                reason='Two original-prior physical systems fit every sample above this closed noise ceiling and differ by more than twice tolerance')
        else:
            result['reason'] = 'The free-coordinate pair does not strictly exceed twice the requested tolerances'
    except (_Uncertified, ZeroDivisionError, ArithmeticError, ValueError) as exc:
        result['reason'] = str(exc)
    result.update(prior_cap_evidence=caps, native_chart_checks=chart_checks,
                  positive_guard_lower_bounds_exact=guards)
    return result


def observation_ambiguity_bound(record, *, eta, tolerance=F(1,1000), bits=192,
                                 model=MODEL, grid=GRID):
    """Evaluate the fresh NO-only bound; never accept caller-supplied proofs."""
    noise = _q(eta, 'eta')
    if noise < 0:
        raise ValueError('eta must be nonnegative')
    proof = certify_one_active_regime(record, tolerance=tolerance, bits=bits, model=model, grid=grid)
    applies = (proof['status'] == 'CERTIFIED_AMBIGUITY_REGIME' and
               proof['all_supplied_samples_used'] is True and
               proof['all_physical_guards_certified'] is True and
               proof['nonrecoverable_for_all_eta_at_or_above_threshold'] is True and
               noise >= F(*proof['eta_upper_exact']))
    return dict(schema='observation_only_ambiguity_decision.v1',
        status='NOT_RECOVERABLE' if applies else 'UNRESOLVED',
        can_recover=False if applies else None, eta_exact=_pair(noise), proof=proof,
        positive_recovery_claim=False, parameters=None, reconstruction_performed=False,
        reason='Certified whole-record ambiguity bound applies' if applies else
               'This sufficient obstruction does not decide the requested recovery')


def verify_one_active_regime(proof):
    """Replay exact inputs and all arithmetic; modified evidence fails closed."""
    if not isinstance(proof, dict) or proof.get('schema') != SCHEMA:
        raise ValueError('Unsupported one-active-prism proof')
    binding = proof.get('input_binding', {})
    try:
        y = [[F(*v) for v in row] for row in binding['observations_exact']]
        tol = [F(*v) for v in binding['tolerance_exact']]
        fresh = certify_one_active_regime(y, tolerance=tol, bits=proof['bits'],
            model=binding['model'], grid=binding['grid'])
    except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        raise ValueError('Malformed one-active-prism proof binding') from exc
    if fresh != proof:
        raise ValueError('One-active-prism proof does not match fresh exact replay')
    return dict(verified=True, input_sha256=fresh['input_sha256'], status=fresh['status'])
