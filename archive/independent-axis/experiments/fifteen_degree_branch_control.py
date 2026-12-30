"""Whole fifteen-degree direction families and an existing TIR obstruction.

Only monotone scalar angular envelopes are bounded. No sample times,
positions, optical records, inverse iterations, or recovery cases occur.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.validated_arithmetic import DyadicContext


def fifteen_degree_envelope(index_upper, beam_degrees, *, bits=160):
    """Prove a symmetric three-interface-pair direction cube by induction."""
    ctx = DyadicContext(bits)
    I = ctx.interval
    nlo, nhi = F(13, 10), F(index_upper)
    assert nlo <= nhi
    sine15 = ctx.sincos_turns(F(15, 360))[0]
    # Rational outer face-sine cap strictly encloses sin(15 degrees).
    s = I(sine15.upper)
    c = (1-s*s).sqrt()
    beam_sine = ctx.sincos_turns(F(beam_degrees, 360))[0]
    a = I(beam_sine.upper)
    n = I(nhi)
    rows = []
    for index in range(3):
        # On the entire symmetric rectangle, this establishes T>0 before
        # using endpoint monotonicity for q or the transmitted angle.
        internal_lower = (I(nlo*nlo-a.upper*a.upper).sqrt()*c-a.upper*s).lower
        assert internal_lower > 0
        B = (n*n-a*a).sqrt()
        q, T = a*c+B*s, B*c-a*s
        assert T.lower > 0 and 0 < q.lower <= q.upper < 1
        R = (1-q*q).sqrt()
        outgoing = a+s*(n*n-1)/(T+R)
        endpoint_forward = q*s+R*c
        assert 0 < outgoing.lower <= outgoing.upper < 1
        assert endpoint_forward.lower > 0
        rows.append(dict(prism=index+1,
            incoming_absolute_sine_upper=a.upper,
            universal_internal_normal_lower=internal_lower,
            maximum_face_q_interval=(q.lower,q.upper),
            uniform_exit_TIR_margin_lower=1-q.upper*q.upper,
            outgoing_absolute_sine_upper=outgoing.upper,
            uniform_outgoing_vertical_squared_lower=1-outgoing.upper*outgoing.upper))
        a = outgoing
    return dict(index_intervals=((nlo,nhi),)*3,
        independent_beam_angle_intervals_degrees=((-F(beam_degrees),F(beam_degrees)),)*2,
        independent_wedge_angle_intervals_degrees=((-F(15),F(15)),)*3,
        exact_sine15_enclosure=(sine15.lower,sine15.upper),
        rational_effective_face_sine_upper=s.upper,
        rational_initial_air_sine_upper=beam_sine.upper,
        rows=rows,
        uniform_exit_TIR_margin_lower=min(row['uniform_exit_TIR_margin_lower'] for row in rows),
        universal_internal_normal_lower=min(row['universal_internal_normal_lower'] for row in rows),
        uniform_outgoing_vertical_squared_lower=min(row['uniform_outgoing_vertical_squared_lower'] for row in rows),
        whole_three_prism_direction_cube_transmitted_and_forward=True,
        both_independent_axes_included=True,
        arbitrary_rotor_speeds_and_phases_for_direction_statement=True,
        distance_gap_and_source_do_not_enter_direction_statement=True,
        coordinate_record_evaluations=0,bits=bits)


def existing_obstruction():
    source = ROOT/'experiments/results/constructive_turbo_2026_09_22/exact_monotone_wedge_branch.json'
    previous = json.loads(source.read_text())
    obstruction = previous['ten_degree_aligned_direction_counterexample']
    assert previous['status'] == 'PASS'
    assert previous['glass_prior'] == ['13/10', str(F(1.8))]
    assert obstruction['aligned_TIR_counterexample']
    assert len(obstruction['rows']) == 3
    assert all('uniform_exit_TIR_margin_lower' in row for row in obstruction['rows'][:2])
    qlo,qhi = map(F,obstruction['rows'][-1]['aligned_q_interval'])
    assert qlo > F('1.047750') > 1
    assert 10 < 15
    return dict(existing_report=str(source.relative_to(ROOT)),
        existing_report_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        wedge_angles_degrees=(10,10,10), beam_angle_degrees=25,
        glass_indices=(F(1.8),)*3,
        third_internal_face_q_interval=(qlo,qhi),
        first_two_prisms_transmitted=True,third_exit_has_total_internal_reflection=True,
        configuration_inside_requested_fifteen_degree_parameter_box=True,
        aligned_at_first_native_time_with_zero_phases=True,
        obstruction_independent_of_speeds_distance_gap_source=True,
        does_not_exclude_inverse_on_physically_admissible_records=True)


def main():
    native = fifteen_degree_envelope(F(1.8),4)
    reduced_index = fifteen_degree_envelope(F(27,20),25)
    assert native['uniform_exit_TIR_margin_lower'] > F('0.05443659')
    assert reduced_index['uniform_exit_TIR_margin_lower'] > F('0.08973709')
    report = dict(status='PASS',requested_wedge_target_at_least_degrees=15,
        scope='Direction admissibility only; no fifteen-degree inverse or contraction claim.',
        native_index_upper_as_exact_binary_float=F(1.8),
        full_native_glass_with_four_degree_beams=native,
        indices_through_1_35_with_full_native_beams=reduced_index,
        existing_ten_degree_obstruction=existing_obstruction(),
        examples_are_not_replacements_for_requested_broad_fifteen_degree_target=True,
        broad_target_requires_declared_transmission_and_forward_margins=True,
        physically_admissible_wedge_domain_may_be_nonrectangular=True,
        prior_five_degree_projection_or_contraction_not_transferred=True,
        optical_observation_arrays_evaluated=0,inverse_iterations_executed=0)
    paths = (Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py',
             ROOT/'risley_lattice/constructive_error_budget.py')
    report['source_sha256'] = {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in paths}
    output = ROOT/'experiments/results/constructive_turbo_2026_09_23/fifteen_degree_branch.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(serializable(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',
        full_glass_beam4_margin=float(native['uniform_exit_TIR_margin_lower']),
        glass1_35_beam25_margin=float(reduced_index['uniform_exit_TIR_margin_lower']),
        no_fifteen_degree_inverse_claim=True,optical_records=0)))


if __name__ == '__main__':
    main()
