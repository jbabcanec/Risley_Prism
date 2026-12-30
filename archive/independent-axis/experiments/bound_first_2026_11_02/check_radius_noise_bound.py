"""Exact scalar controls for the conditional theorem evaluator, no optics.

These controls test threshold endpoints, degenerate quadratics, native
scaling and a fully explicit affine contraction. They authenticate no
physical domain and claim no optical recovery result.
"""
from copy import deepcopy
from fractions import Fraction as F
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('radius_noise_bound', ROOT / 'risley_lattice/radius_noise_bound.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
build = MODULE.build_radius_noise_bound
evaluate = MODULE.evaluate_noise


def read(value):
    return F(*value)


def main():
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    def reject(name, function):
        try:
            function()
        except (TypeError, ValueError):
            checks.append(name)
        else:
            raise AssertionError(name + ': invalid input accepted')

    base = dict(Y=F(1, 10), Z=F(1, 2), L=F(2), Mxx=0, Mxh=0, Mhh=0,
        r=1, r_bar=1, epsilon_bar=1, native_scale=[F(1)] * 18,
        tolerances=[F(1, 1000)] * 18,
        domain_evidence=dict(model='scalar_control_only', record_sha256='0' * 64,
            majorant_evidence='explicit affine map; no optics',
            domain_evidence='[-1,1] scalar control', branch_evidence='identity scalar chart',
            coverage_scope='scalar test only; no optical claim'))

    def make(**changes):
        return build(**dict(base, **changes))

    linear = make()
    check('linear_accuracy_threshold_is_exact',
          read(linear['guaranteed_noise_interval']['upper']) == F(1, 4000))
    edge = evaluate(linear, F(1, 4000))
    check('native_accuracy_equality_is_allowed', edge['conditional_native_accuracy_bound_met'])
    check('no_false_finite_count_without_noise_slack',
          edge['nominal_iteration_bound']['iterations'] is None)
    check('larger_noise_can_converge_without_accuracy',
          evaluate(linear, F(1, 2000))['status'] == 'CONDITIONAL_CONVERGENCE_ONLY')
    check('domain_bound_enforced', evaluate(linear, F(2))['status'] == 'OUTSIDE_SUFFICIENT_BOUND')

    # Explicit map Psi_h(x)=1/10+x/2+2h. Its exact fixed point is 1/5+4h.
    epsilon = F(1, 8000)
    evaluated = evaluate(linear, epsilon)
    n = evaluated['nominal_iteration_bound']['iterations']
    x = F(-1)
    for _ in range(n):
        x = F(1, 10) + x / 2
    nominal = F(1, 5)
    actual_iteration_error = abs(x - nominal)
    check('explicit_map_iteration_bound', actual_iteration_error <= read(evaluated['nominal_iteration_bound']['scaled_error_upper']))
    for h in (-epsilon, F(0), epsilon):
        check('explicit_map_total_error_' + str(h), abs(x - (nominal + 4 * h)) <= F(1, 1000))
    check('combined_error_report_is_within_native_target',
          all(read(v) <= F(1, 1000) for v in evaluated['nominal_iteration_bound']['combined_native_error_upper']))

    quadratic = make(Y=0, Z=0, L=0, Mhh=1, epsilon_bar=10,
                     tolerances=[F(10)] * 18, bits=8)
    cap = quadratic['thresholds']['self_map']
    lo = read(cap['lower']); hi = read(cap['upper'])
    check('irrational_root_is_enclosed_outward', lo * lo < 2 < hi * hi)
    check('irrational_endpoint_is_only_sufficient_inner_bound', not cap['exact_rational'])
    check('irrational_inner_endpoint_passes_direct_inequalities', evaluate(quadratic, lo)['conditional_convergence_bound_met'])
    check('irrational_upper_endpoint_fails_self_map', not evaluate(quadratic, hi)['self_map_bound_met'])
    # A very small root must not divide by a zero rounded sqrt lower bound.
    tiny = make(Y=1-F(1, 10**40), Z=0, L=0, Mhh=1,
                tolerances=[F(10)] * 18, bits=8)
    tiny_cap = tiny['thresholds']['self_map']
    check('sub_grid_quadratic_root_has_positive_inner_bound', read(tiny_cap['lower']) > 0)
    check('sub_grid_quadratic_root_is_sound', evaluate(tiny, read(tiny_cap['lower']))['conditional_convergence_bound_met'])

    strict = make(Y=0, Z=0, L=0, Mxx=F(1, 2), Mxh=1,
                  tolerances=[F(10)] * 18)
    check('contraction_endpoint_is_open', strict['guaranteed_noise_interval']['upper'] == [1, 2]
          and not strict['guaranteed_noise_interval']['upper_included'])
    check('contraction_equality_rejected', not evaluate(strict, F(1, 2))['strict_contraction_bound_met'])
    check('strict_interior_accepted', evaluate(strict, F(499, 1000))['conditional_convergence_bound_met'])

    only_zero = make(Y=1, Z=0, L=1)
    check('zero_self_map_slack_means_singleton_when_noise_enters',
          only_zero['guaranteed_noise_interval']['upper'] == [0, 1])
    check('zero_noise_singleton_valid', evaluate(only_zero, 0)['conditional_native_accuracy_bound_met'])
    check('positive_noise_fails_zero_slack', not evaluate(only_zero, F(1, 10**20))['self_map_bound_met'])
    no_noise_dependence = make(Y=1, Z=0, L=0)
    check('zero_slack_constant_map_retains_entire_domain',
          no_noise_dependence['guaranteed_noise_interval']['upper'] == [1, 1])
    check('constant_map_finite_count_at_endpoint',
          evaluate(no_noise_dependence, 1)['nominal_iteration_bound']['iterations'] == 1)
    check('negative_self_map_slack_not_impossibility',
          make(Y=2)['status'] == 'NO_CERTIFIED_NOISE_IN_THIS_RADIUS')
    check('nominal_contraction_equality_has_no_guarantee',
          make(Z=1)['guaranteed_noise_interval'] is None)
    check('zero_domain_noise_is_valid_singleton',
          make(epsilon_bar=0)['guaranteed_noise_interval']['upper'] == [0, 1])

    shear = [[F(int(i == j)) for j in range(18)] for i in range(18)]
    shear[0][1] = F(2)
    adapted = make(native_scale=shear)
    check('adapted_native_scale_charges_full_row_sum',
          adapted['derived']['native_row_sums'][0] == [3, 1])
    check('adapted_native_scale_limits_accuracy',
          adapted['guaranteed_noise_interval']['upper'] == [1, 12000])
    singular = deepcopy(shear); singular[-1] = [F(0)] * 18
    reject('singular_scale_rejected', lambda: make(native_scale=singular))
    reject('zero_diagonal_scale_rejected', lambda: make(native_scale=[0] * 18))
    reject('wrong_native_dimension_rejected', lambda: make(tolerances=[F(1)]))
    reject('float_majorant_rejected', lambda: make(L=2.0))
    reject('float_noise_rejected', lambda: evaluate(linear, 0.0))
    reject('boolean_majorant_rejected', lambda: make(L=True))
    reject('negative_majorant_rejected', lambda: make(Mhh=-1))
    reject('negative_noise_rejected', lambda: evaluate(linear, -1))
    reject('radius_outside_certified_domain_rejected', lambda: make(r_bar=F(1, 2)))
    reject('missing_domain_evidence_rejected', lambda: make(domain_evidence={}))
    altered = deepcopy(linear); altered['derived']['q0'] = [0, 1]
    reject('derived_certificate_mutation_rejected', lambda: evaluate(altered, 0))
    check('evidence_metadata_does_not_prove_optical_applicability',
          not linear['applicability']['global_recovery_proved']
          and not linear['applicability']['optical_majorants_authenticated'])

    # Independent direct checks of all emitted rational upper endpoints.
    for Y in (F(0), F(1, 8), F(7, 8)):
        for Z in (F(0), F(1, 4), F(3, 4)):
            for Mxx in (F(0), F(1, 4)):
                for Mxh in (F(0), F(1, 3)):
                    for Mhh in (F(0), F(2, 3)):
                        item = make(Y=Y, Z=Z, L=F(1, 5), Mxx=Mxx,
                                    Mxh=Mxh, Mhh=Mhh, bits=32)
                        interval = item['guaranteed_noise_interval']
                        if interval is None:
                            continue
                        e = read(interval['upper'])
                        if not interval['upper_included']:
                            e /= 2
                        p = Y + F(1, 5)*e + Mhh*e*e/2 + (Z+Mxh*e) + Mxx/2 - 1
                        q = Z + Mxx + Mxh*e
                        error = ((F(1, 5)+Mxh)*e+Mhh*e*e/2)/(1-Z-Mxx)
                        check('direct_rational_endpoint_' + str((Y,Z,Mxx,Mxh,Mhh)),
                              p <= 0 and q < 1 and e <= 1 and error <= F(1, 1000))
    print(json.dumps(dict(status='PASS', checks=len(checks), scope='exact scalar theorem only; no optical applicability',
                          check_names=checks), indent=2))


if __name__ == '__main__':
    main()
