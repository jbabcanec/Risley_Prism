"""Exact scalar controls for the finite-grid topological obstruction.

No optical model import/evaluation, archive read or inverse decision. NumPy is
used only to reproduce canonical timestamps, then converted to exact rationals.
These controls do not compute a Borsuk pair or prove the topological theorem.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROOF = 'paper/ATTACK_FINITE_DATA_2026_09_17.md'
SOURCE = 'experiments/attack_finite_data_controls.py'
BINDINGS = (
    SOURCE, PROOF, 'risley_lattice/model.py', 'risley_lattice/fmodel.py',
    'risley_lattice/exact_prior.py', 'risley_lattice/algebraic_graph.py',
    'reverse_problem_v2/core.py', 'paper/OUTSIDE_OBSERVABILITY_2026_09_17.md',
)


def fraction_json(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {str(k): fraction_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [fraction_json(v) for v in value]
    return value


def read_prior_without_import():
    """Interpret only native prior literal list expressions; execute no model."""
    tree = ast.parse((ROOT / 'risley_lattice/model.py').read_text(encoding='utf-8'))

    def scalar(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return F(node.value)
        if isinstance(node, ast.List):
            return [scalar(x) for x in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -scalar(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return scalar(node.left) + scalar(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left, right = scalar(node.left), scalar(node.right)
            if isinstance(left, list) and isinstance(right, F) and right.denominator == 1:
                return left * right.numerator
        raise ValueError('Unrecognized prior literal: ' + ast.dump(node))

    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == 'NAMES':
            found[target.id] = ast.literal_eval(node.value)
        if target.id in ('LO', 'HI'):
            call = node.value
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                    or not isinstance(call.func.value, ast.Name)
                    or call.func.value.id != 'np' or call.func.attr != 'array'):
                raise ValueError('Native prior is no longer a direct np.array literal')
            found[target.id] = scalar(call.args[0])
    if set(found) != {'NAMES', 'LO', 'HI'}:
        raise ValueError('Missing native prior literal')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError('Refusing to overwrite existing evidence: ' + str(out))

    checks = []

    def check(name, condition, **evidence):
        if not condition:
            raise AssertionError(name + ': ' + repr(evidence))
        checks.append(dict(name=name, passed=True, **evidence))

    prior = read_prior_without_import()
    check('all_18_prior_coordinates',
          len(prior['NAMES']) == len(prior['LO']) == len(prior['HI']) == 18)
    check('original_binary64_index_endpoints',
          prior['LO'][9] == F(5854679515581645, 4503599627370496)
          and prior['HI'][9] == F(8106479329266893, 4503599627370496))

    eps = F(1, 100)
    cubes = []
    for q, dimension, stop in ((6, 13, 16), (7, 15, 18)):
        speed = F(20, q)
        center = [speed] * 3 + [F(1)] * 3 + [F(0)] * 3 + [F(3, 2)] * 3
        center += [F(100), F(6), F(0), F(0), F(0), F(0)]
        varying = list(range(3, stop))
        half_widths = [eps if j in varying else F(0) for j in range(18)]
        check(f'q{q}_domain_dimension', len(varying) == dimension)
        for j, name in enumerate(prior['NAMES']):
            lower, upper = center[j] - half_widths[j], center[j] + half_widths[j]
            check(f'q{q}_strict_prior_{name}',
                  prior['LO'][j] < lower <= upper < prior['HI'][j],
                  interval=[lower, upper], original=[prior['LO'][j], prior['HI'][j]])
        check(f'q{q}_nonzero_wedges_and_speeds',
              all(center[j] - half_widths[j] > 0 for j in range(6)))
        check(f'q{q}_alltime_small_angle_hypotheses',
              all(abs(center[j]) + half_widths[j] < 2 for j in (3, 4, 5))
              and all(abs(center[j]) + half_widths[j] < 5 for j in (14, 15)))
        for signs_code in range(8):
            signs = tuple(1 if signs_code & (1 << j) else -1 for j in range(3))
            states = [tuple((s * speed * F(k, 20)) % 1 for s in signs)
                      for k in range(200)]
            check(f'q{q}_signs{signs_code}_exact_states',
                  len(set(states)) == q
                  and all(states[k] == states[k % q] for k in range(200)))
            check(f'q{q}_signs{signs_code}_integer_period',
                  all(s * speed * F(q, 20) in (F(-1), F(1)) for s in signs))
        check(f'q{q}_borsuk_dimension', 2 * q <= dimension - 1,
              sphere_dimension=dimension - 1, observation_dimension=2 * q)
        check(f'q{q}_native_separation_floor', 2 * eps == F(1, 50)
              and eps > F(1, 1000) and eps > F.from_float(0.001))
        cubes.append(dict(period=q, dimension=dimension, center=center,
                          varying_indices=varying, native_half_width=eps,
                          endpoint_native_separation=2 * eps, minimax_floor=eps))

    for q in range(1, 6):
        check(f'period{q}_smallest_nonzero_speed_exceeds_prior', F(20, q) > F(7, 2))
    check('full_nonspeed_necessary_eight_configurations', 2 * 7 < 15 <= 2 * 8)
    check('generic_local_fiber_dimension_bounds', 15 - 12 == 3
          and 13 - 12 == 1 and 15 - 14 == 1)

    # Machin identity and alternating series give a rational pi enclosure.
    def atan_bracket(denominator, even_terms):
        x = F(1, denominator)
        lower = sum((-1) ** j * x ** (2 * j + 1) / (2 * j + 1)
                    for j in range(even_terms))
        return lower, lower + x ** (2 * even_terms + 1) / (2 * even_terms + 1)

    a5_lo, a5_hi = atan_bracket(5, 8)
    a239_lo, a239_hi = atan_bracket(239, 2)
    pi_lo, pi_hi = 16 * a5_lo - 4 * a239_hi, 16 * a5_hi - 4 * a239_lo
    check('pi_rational_enclosure', F(31, 10) < pi_lo < pi_hi < F(22, 7))
    angle_lo = F(99, 100) * F(31, 10) / 180
    angle_hi = F(101, 100) * F(22, 7) / 180
    phase_hi = F(1, 100) * F(22, 7) / 180
    check('six_state_angular_caps', angle_lo == F(341, 20000)
          and angle_hi < F(1, 25) and phase_hi < F(1, 5000))
    normal_lo = angle_lo * (1 - F(1, 25) ** 2 / 6) * (1 - phase_hi ** 2 / 2)
    check('six_state_initial_normals_positive', normal_lo > F(1, 60))
    check('six_state_initial_beam_slope', phase_hi / (1 - phase_hi ** 2 / 2) < F(1, 4000))
    e1_lower = (-F(3, 2000) - 3 * F(1, 5000)) / F(49, 50)
    check('six_state_first_exit_position', e1_lower > -F(1, 400))
    check('six_state_first_exit_direction', -F(1, 5000) + F(1, 300) > F(3, 1000))
    check('six_state_positive_position_gain', 0 < 1 - F(1, 24) * F(5, 8) < 1)
    check('six_state_second_entry_position', -F(1, 400) + 5 * F(3, 1000) == F(1, 80))
    check('six_state_half_turn_index', F(10, 3) * F(3, 20) == F(1, 2))

    for dimension in (13, 15):
        vectors = [
            [F(1)] * dimension,
            [F(1)] + [F(0)] * (dimension - 1),
            [F((-1) ** j * (j + 1), dimension) for j in range(dimension)],
        ]
        for v_index, vector in enumerate(vectors):
            norm = max(abs(v) for v in vector)
            plus = [eps * v / norm for v in vector]
            minus = [eps * (-v) / norm for v in vector]
            check(f'cube_boundary_d{dimension}_v{v_index}',
                  max(abs(v) for v in plus) == eps
                  and all(a == -b for a, b in zip(plus, minus))
                  and max(abs(a - b) for a, b in zip(plus, minus)) == 2 * eps)

    # Pure scalar consequences of the already proved normal sensitivity bound.
    m = (F(1352), F(1208), F(1043))
    time_lipschitz = sum(m) * F(22, 25)
    speed_lipschitz_per_time = sum(m) * F(44, 175)
    check('time_lipschitz_constant', time_lipschitz == F(79266, 25)
          and time_lipschitz < 3200)
    check('phase_rate_prior_bound', 2 * F(22, 7) * F(7, 2) == 22)
    check('speed_lipschitz_constant', speed_lipschitz_per_time == F(158532, 175))

    # Reproduce only timestamp creation from canonical fmodel/core, no optics.
    times = np.arange(0, 10.0, 10.0 / 200)[:200]
    exact_times = [F.from_float(float(t)) for t in times]
    errors = [abs(t - F(k, 20)) for k, t in enumerate(exact_times)]
    delta_t = max(errors)
    max_indices = [k for k, error in enumerate(errors) if error == delta_t]
    check('timestamp_count_and_horizon', len(times) == 200
          and min(exact_times) == 0 and max(exact_times) < 10)
    check('timestamp_perturbation_exact', delta_t == F(1, 703687441776640)
          and max_indices == [192, 197], maximum_indices=max_indices,
          exact_max_error=delta_t)
    check('literal_times_differ_from_rational_grid', any(error != 0 for error in errors))
    eta_midpoint = time_lipschitz * delta_t
    eta_clean = 2 * eta_midpoint
    check('stored_time_midpoint_allowance', eta_midpoint == F(39633, 8796093022208000))
    check('stored_time_clean_allowance', eta_clean == F(39633, 4398046511104000)
          and eta_clean < F(1, 10 ** 11))

    delta_speed = F(1, 10 ** 10)
    perturbed_speeds = [F(10, 3) - delta_speed, F(10, 3), F(10, 3) + delta_speed]
    check('perturbed_speeds_distinct_nonzero_in_prior',
          len(set(perturbed_speeds)) == 3 and all(0 < n < F(7, 2) for n in perturbed_speeds))
    eta_distinct_midpoint = speed_lipschitz_per_time * 10 * delta_speed + eta_midpoint
    check('distinct_speed_midpoint_allowance', eta_distinct_midpoint < F(1, 10 ** 6),
          exact_upper_bound=eta_distinct_midpoint)
    check('distinct_speed_clean_allowance', 2 * eta_distinct_midpoint < F(1, 500000))

    report = dict(
        schema_version=1,
        scope='Exact rational/scalar controls for stated mathematical theorem; no witness located',
        optical_forward_evaluations=0, inverse_decisions=0, archive_reads=0,
        borsuk_pair_computed=False, topological_theorem_machine_checked=False,
        arbitrary_estimator_minimax_floor=eps,
        noiseless_time_contract='exact rational times t_k=k/20; exact real witness speeds',
        stored_time_conclusion='finite-noise only for ideal mathematical optical outputs',
        floating_optical_discrepancy_certified=False,
        source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in BINDINGS},
        checks_passed=len(checks), checks=checks, cubes=cubes,
        timestamp_control=dict(numpy_version=np.__version__,
                               expression='np.arange(0, 10.0, 10.0 / 200)[:200]',
                               delta_t=delta_t, maximum_indices=max_indices,
                               timestamps_exact=exact_times,
                               eta_midpoint=eta_midpoint, eta_clean=eta_clean),
        distinct_speed_control=dict(delta_speed=delta_speed, speeds=perturbed_speeds,
                                    horizon=F(10), eta_midpoint=eta_distinct_midpoint,
                                    eta_clean=2 * eta_distinct_midpoint),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(fraction_json(report), handle, indent=2)
        handle.write('\n')
    print(json.dumps(dict(report=str(out), checks_passed=len(checks),
                          optical_forward_evaluations=0, inverse_decisions=0,
                          archive_reads=0, borsuk_pair_computed=False)))


if __name__ == '__main__':
    main()
