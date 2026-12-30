"""Decide from proved bounds before doing numerical recovery.

No optimization campaign or global subdivision is launched by this entry
point. It either uses a reusable proved regime, proves actual ambiguity, or
returns the explicit bound that is insufficient for the requested accuracy.

An independently declared hardware regime is an additional assumption, never
an inferred restriction on the original prior. Without that assumption, only
complete original-prior evidence may justify a positive result.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .global_cover_bound import (_record, _scalar, original_prior_bound,
                                completed_cover_bound, pair)
from .noise_regime import certify_flat_record_regime, certify_ambiguity_regime, regime_applies
from .model import LO, HI, NAMES


def bound_first18(pattern, *, eta, tolerance=F(1, 1000),
                  uniform_regime=None, ambiguity_endpoints=None,
                  use_completed_cover=False, assume_declared_domain=False):
    """Return a proved outcome or the exact limit of the available guarantee.

    ``uniform_regime`` must be made by ``certify_uniform18`` from a declared
    hardware domain, independent of fitted truth. Its optical proof is freshly
    replayed before recovery. By default the complete original-prior envelope
    must lie inside that domain. Only explicit ``assume_declared_domain=True``
    substitutes the domain-membership assumption and permits a conditional result.
    ``ambiguity_endpoints`` are proposals only and are freshly checked against
    these observations. They never change the inference prior.
    ``use_completed_cover`` opts into the registered frozen global evidence;
    its record/noise applicability and complete dependency closure are checked.
    """
    started = time.monotonic()
    if type(assume_declared_domain) is not bool or (assume_declared_domain and uniform_regime is None):
        raise ValueError('Declared-domain assumption requires an explicit uniform regime')
    y, noise = _record(pattern), _scalar(eta)
    # This validates every tolerance even on an early negative path.
    prior = original_prior_bound(tolerance)
    tol = tuple(F(*q) for q in prior['tolerance_exact'])
    result = dict(schema='bound_first_native18.v1', status='OUTSIDE_CERTIFIED_REGIME',
        can_recover=None, parameters=None, model='independent_axis', clock='ideal_k_over_20',
        native_names=list(NAMES), unknown_coordinates=18,
        original_prior=dict(lower=LO.tolist(), upper=HI.tolist()),
        eta_exact=pair(noise), tolerance_exact=list(map(pair, tol)),
        record_sha256=hashlib.sha256(np.asarray(y, dtype='<f8').tobytes()).hexdigest(),
        search_launched=False, truth_input_used=False, bounds={},
        scope='original prior unless an independently declared hardware regime is supplied',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        implementation_sources={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('bound_first.py','global_cover_bound.py','noise_regime.py','decision_clock.py',
                         'fmodel.py','ivx.py','model.py','prior_accuracy_floor.py',
                         'constant_scan_bound.py','observation_ambiguity_bound.py')})

    def finish(reason):
        result.update(reason=reason, seconds=time.monotonic()-started)
        return result

    from .prior_accuracy_floor import original_prior_accuracy_floor
    result['bounds']['uniform_original_prior_limit'] = original_prior_accuracy_floor(tol)
    # This worst-case theorem never supplies a verdict on the current record.
    # The following bounds do: they construct indistinguishable explanations
    # and certify their residual against every supplied observation.
    negative = certify_flat_record_regime(y, tolerance=tol)
    result['bounds']['constant_family_impossibility'] = negative
    if regime_applies(negative, noise) and not assume_declared_domain:
        result.update(status='NOT_RECOVERABLE', can_recover=False,
                      ambiguity_evidence=negative)
        return finish('an_exact_physical_ambiguity_family_applies_at_this_noise_allowance')

    if not assume_declared_domain:
        from .constant_scan_bound import constant_scan_bound
        expanded = constant_scan_bound(y, noise, tolerance=tol)
        result['bounds']['expanded_constant_family_impossibility'] = expanded
        if expanded['status'] == 'NOT_RECOVERABLE':
            result.update(status='NOT_RECOVERABLE', can_recover=False,
                          ambiguity_evidence=expanded)
            return finish('expanded_constant_scan_bound_proves_indistinguishable_original_prior_systems')
        if len(y) >= 2:
            from .observation_ambiguity_bound import observation_ambiguity_bound
            moving = observation_ambiguity_bound(y, eta=noise, tolerance=tol)
            result['bounds']['nonconstant_family_impossibility'] = moving['proof']
            if moving['status'] == 'NOT_RECOVERABLE':
                result.update(status='NOT_RECOVERABLE', can_recover=False,
                              ambiguity_evidence=moving['proof'])
                return finish('nonconstant_scan_bound_proves_indistinguishable_original_prior_systems')

    if ambiguity_endpoints is not None:
        if len(ambiguity_endpoints) != 2:
            raise ValueError('Exactly two ambiguity endpoint proposals required')
        negative = certify_ambiguity_regime(*ambiguity_endpoints, y, tolerance=tol)
        result['bounds']['proposed_pair_impossibility'] = negative
        # A full-prior negative need not apply to an independently restricted
        # domain; its witnesses could lie outside that domain.
        if regime_applies(negative, noise) and not assume_declared_domain:
            result.update(status='NOT_RECOVERABLE', can_recover=False,
                          ambiguity_evidence=negative)
            return finish('verified_physical_pair_applies_at_every_noise_above_its_threshold')

    if uniform_regime is not None:
        from .uniform18 import solve_uniform18, verify_uniform18
        proof = verify_uniform18(uniform_regime)
        if not proof['certified']:
            result['bounds']['declared_hardware_regime'] = proof
            return finish('uniform_regime_did_not_pass_its_sufficient_bound')
        if not assume_declared_domain:
            envelope = prior
            if use_completed_cover:
                saved = completed_cover_bound(y, eta=noise, tolerance=tol)
                result['bounds']['completed_global_cover'] = saved
                if saved['status'] == 'CERTIFIED_GLOBAL_ERROR_BOUND':
                    envelope = saved['bound']
            contained = all(F(*a) <= F(*b) <= F(*c) <= F(*d)
                for a,b,c,d in zip(proof['domain_lower_exact'], envelope['envelope_lower_exact'],
                                   envelope['envelope_upper_exact'], proof['domain_upper_exact']))
            result['bounds']['global_domain_coverage'] = dict(
                proved=contained, method=envelope['evidence'],
                supplied_domain_is_not_assumed_to_contain_truth=True)
            if not contained:
                return finish('complete_original_prior_cover_not_proved_inside_the_certified_regime')
        # The certificate's requested accuracy must match this invocation.
        # The solver independently authenticates and reconstructs its contents.
        solved = solve_uniform18(y, uniform_regime, eta=noise)
        result['bounds']['declared_hardware_regime'] = solved
        result['declared_hardware_domain_supplied'] = True
        result['domain_membership_assumed'] = assume_declared_domain
        result['scope'] = ('conditional on the explicitly declared hardware domain and hard data error'
                           if assume_declared_domain else 'all compatible systems in the original prior')
        # Normalize only after inspecting the solver's authenticated output.
        if solved.get('certified') is True:
            errors = [F(*v) for v in solved['native_error_bounds_exact']]
            if all(b <= t for b,t in zip(errors, tol)):
                result['guaranteed_native_error_bounds_exact'] = solved['native_error_bounds_exact']
                if assume_declared_domain:
                    result.update(status='CONDITIONAL_RECOVERY', can_recover=True, parameters=solved['parameters'])
                    return finish('proved_bound_and_iteration_budget_met_on_the_declared_domain')
                from .decision_clock import assess_point_ideal
                point = assess_point_ideal(solved['parameters'], y, eta=float(noise))
                result['estimate_point_check'] = point
                if (point.get('physical_branch') == 'certified' and
                        point.get('residual_upper') is not None and F(point['residual_upper']) <= noise):
                    result.update(status='SOLVED', can_recover=True, parameters=solved['parameters'])
                    return finish('original_prior_domain_coverage_and_certified_iteration_with_physical_existence')
                result['guaranteed_estimate_if_consistent'] = solved['parameters']
                return finish('global_accuracy_bound_met_but_physical_existence_not_established')
        return finish('declared_hardware_regime_does_not_establish_the_requested_accuracy')

    envelope = prior
    result['bounds']['original_prior'] = prior
    if use_completed_cover:
        saved = completed_cover_bound(y, eta=noise, tolerance=tol)
        result['bounds']['completed_global_cover'] = saved
        if saved['status'] == 'CERTIFIED_GLOBAL_ERROR_BOUND':
            envelope = saved['bound']
    result['available_global_native_error_bounds_exact'] = envelope['native_error_bounds_exact']
    result['coordinates_within_requested_tolerance'] = envelope['coordinates_within_tolerance']
    if not envelope['within_requested_tolerance']:
        return finish('available_proved_global_bound_exceeds_requested_accuracy_not_an_impossibility_claim')

    # A complete envelope supplies an estimate. Physical existence is checked
    # separately; no vacuous success on inconsistent observations is allowed.
    from .decision_clock import assess_point_ideal
    estimate = envelope['estimate']
    represented_noise = float(noise)
    if not np.isfinite(represented_noise):
        return finish('noise_not_representable_for_point_oracle')
    # The oracle is only used to generate a bound. Compare its upper residual
    # with the caller's exact allowance ourselves.
    point = assess_point_ideal(estimate, y, eta=represented_noise)
    result['estimate_point_check'] = point
    if (point.get('physical_branch') == 'certified' and
            point.get('residual_upper') is not None and F(point['residual_upper']) <= noise):
        result.update(status='SOLVED', can_recover=True, parameters=estimate,
                      guaranteed_native_error_bounds_exact=envelope['native_error_bounds_exact'])
        return finish('complete_original_prior_bound_and_full_record_physical_existence')
    result['guaranteed_estimate_if_consistent'] = estimate
    return finish('accuracy_envelope_sufficient_but_physical_existence_not_established')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('certify-domain', help='Prove a regime before observing data')
    prepare.add_argument('input', type=Path, help='JSON: center, radii, count, tolerance')
    prepare.add_argument('--output', type=Path, required=True)
    solve = commands.add_parser('solve', help='Use proved bounds; never launch a new case search')
    solve.add_argument('input', type=Path, help='JSON: positions, eta, optional tolerance')
    solve.add_argument('--regime', type=Path, help='Explicit independently declared hardware certificate')
    solve.add_argument('--assume-declared-domain', action='store_true',
                       help='Explicitly assume hardware belongs to the regime; result is conditional')
    solve.add_argument('--ambiguity-pair', type=Path, help='JSON with endpoints to check freshly')
    solve.add_argument('--completed-cover', action='store_true')
    solve.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new evidence file')
    input_text = args.input.read_text(encoding='utf-8-sig')
    data = json.loads(input_text)
    exact_tolerance = json.loads(input_text, parse_float=F).get('tolerance', F(1,1000))
    if data.get('model', 'independent_axis') != 'independent_axis' or data.get('clock', data.get('grid','ideal_k_over_20')) != 'ideal_k_over_20':
        parser.error('Only independent_axis at exact k/20 is supported')
    if args.command == 'certify-domain':
        from .uniform18 import certify_uniform18
        result = certify_uniform18(data['center'], data['radii'], count=data.get('count',200),
                                   tolerance=exact_tolerance)
    else:
        regime = json.loads(args.regime.read_text()) if args.regime else None
        endpoints = json.loads(args.ambiguity_pair.read_text())['endpoints'] if args.ambiguity_pair else None
        result = bound_first18(data['positions'], eta=data['eta'],
            tolerance=exact_tolerance, uniform_regime=regime,
            ambiguity_endpoints=endpoints, use_completed_cover=args.completed_cover,
            assume_declared_domain=args.assume_declared_domain)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result.get('status'), reason=result.get('reason'),
                         output=str(args.output.resolve()))))


if __name__ == '__main__':
    main()
