"""Exact scalar controls for regular compact strict-accuracy reasoning.

No optical imports/evaluations, inverse solver, archive read or data fixture.
The finite sequence controls support, but do not replace, the symbolic proof.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROOF = 'paper/REGULAR_DECISION_THEORY_2026_09_17.md'
SOURCE = 'experiments/regular_decision_theory_controls.py'
BINDINGS = (
    SOURCE, PROOF,
    'paper/UNIVERSAL_FULL18_THEORY.md',
    'paper/OUTSIDE_CENTER_GEOMETRY_2026_09_17.md',
    'paper/OUTSIDE_OBSERVABILITY_2026_09_17.md',
    'paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md',
    'paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md',
    'paper/ATTACK_GENERIC_SAMPLING_2026_09_17.md',
    'risley_lattice/model.py', 'risley_lattice/exact_prior.py',
    'experiments/results/regular_decision_2026_09_17/initial_syntax_failure_source.py',
    'experiments/results/regular_decision_2026_09_17/initial_syntax_failure.json',
)


def export(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {str(k): export(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [export(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Refusing to overwrite evidence: ' + str(output))
    checks = []

    def check(name, condition, **details):
        if not condition:
            raise AssertionError(name + ': ' + repr(details))
        checks.append(dict(name=name, passed=True, **details))

    # Strict equality remains a real decision boundary on a compact fiber.
    a, b, tau = F(-1), F(1), F(1)
    check('strict_center_interval_empty_at_equality', b - tau == a + tau == 0)
    check('nonstrict_midpoint_attains_tolerance', max(abs(a), abs(b)) == tau)
    check('endpoint_witnesses_native_minimax_radius', (b - a) / 2 == tau)

    # Preserve and reject the initial informal 2^-k schedule.
    scratch_z1 = F(1, 2)
    scratch_w1 = -1 + scratch_z1 / 2
    scratch_z2 = F(1, 4)
    check('rejected_scratch_next_center_is_on_strict_boundary',
          abs(scratch_z2 - scratch_w1) == tau
          and not abs(scratch_z2 - scratch_w1) < tau)

    witnesses = [F(1)]
    rows = []
    for k in range(1, 33):
        z = F(1, 4 ** k)
        w = -1 + z / 2
        check(f'loop{k}_center_fits_all_prior_witnesses',
              all(abs(z - old) < tau for old in witnesses) and a <= z <= b)
        check(f'loop{k}_counterexample_is_compatible_and_strictly_violates',
              a <= w <= b and abs(z - w) == 1 + z / 2 > tau)
        witnesses.append(w)
        lower = max(point - tau for point in witnesses)
        upper = min(point + tau for point in witnesses)
        next_z = z / 4
        check(f'loop{k}_surviving_open_interval_and_next_center',
              lower == 0 and upper == z / 2 and lower < next_z < upper)
        rows.append(dict(index=k, center=z, adversary=w, remaining_interval=[lower, upper],
                         next_center=next_z))

    # Compact compatible-output failure can coexist with arbitrary-output success.
    disconnected = [F(-3, 4), F(3, 4)]
    check('arbitrary_center_can_succeed_on_disconnected_fiber',
          max(abs(point) for point in disconnected) < tau)
    check('every_compatible_center_can_fail_on_same_fiber',
          all(max(abs(center - point) for point in disconnected) >= tau
              for center in disconnected))

    # Pure rational envelope calculations for the already proved optical bounds.
    check('one_tenth_degree_normal_cap', F(1, 10) * F(22, 7) / 180 < F(1, 500))
    p = F(0)
    envelope = []
    for i, gap_upper in enumerate((15, 15, 200), 1):
        u_upper = F(3 * i, 500)
        q_upper = F(3 * i, 400)
        g_upper = F(i - 1, 200)
        e = F(50, 49) * (p + 3 * g_upper)
        p = F(197, 192) * e + gap_upper * q_upper
        check(f'envelope_stage{i}_scalar_direction_bounds',
              q_upper == F(5, 4) * u_upper
              and g_upper == F(5, 6) * F(3 * (i - 1), 500)
              and u_upper < F(1, 2))
        envelope.append(dict(stage=i, u_upper=u_upper, q_upper=q_upper,
                             g_upper=g_upper, exit_position_upper=e,
                             next_position_upper=p))
    check('whole_small_wedge_family_is_moderate', p < 5 < 50,
          exact_output_magnitude_upper=p)
    phase_constant = F(1352) * (F(22, 7) / 180) ** 2
    check('credited_phase_separation_constant', phase_constant == F(40898, 99225))
    check('nonzero_distinct_witness_speeds_fit_original_prior',
          all(0 < speed < F(7, 2) for speed in (F(1), F(2), F(3))))
    check('one_degree_phase_separation_exceeds_native_tolerance',
          F(1) > 2 * F(1, 1000) and -18 <= 0 < 1 <= 18)
    for k in (1, 2, 4, 8, 16):
        epsilon = F(1, 10 * 4 ** k)
        separation_upper = phase_constant * epsilon
        check(f'separation_control{k}_positive_wedge_and_small_gap',
              0 < epsilon <= F(1, 10) and separation_upper < F(1, 4 ** k))

    report = dict(
        schema_version=1,
        source_sha256={path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                       for path in BINDINGS},
        activity='Exact rational scalar controls; no optical model evaluation',
        optical_forward_evaluations=0, optical_inverse_decisions=0, archive_reads=0,
        new_optical_ambiguity_witness_computed=False,
        complete_optical_decision_executed=False,
        proof_status='Analytic induction and credited prior theorems; no full formalization',
        checks_passed=len(checks), checks=checks,
        corrected_loop_prefix=rows,
        rejected_scratch=dict(center1=scratch_z1, adversary1=scratch_w1,
                              center2=scratch_z2,
                              reason='Next center reaches strict tolerance equality and is rejected'),
        optical_envelope_scalar_bounds=envelope,
        exact_output_magnitude_upper=p,
        credited_phase_separation_constant=phase_constant,
        pfaffian_count_claimed=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(export(report), handle, indent=2)
        handle.write('\n')
    print(json.dumps(dict(report=str(output), checks_passed=len(checks),
                          optical_forward_evaluations=0, optical_inverse_decisions=0,
                          archive_reads=0)))


if __name__ == '__main__':
    main()
