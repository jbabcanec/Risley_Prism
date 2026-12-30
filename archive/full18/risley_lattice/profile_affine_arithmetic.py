"""Full-prior arithmetic for the five-coordinate physical profile correction.

Uniform interval and width calculations only; the optional native-output
conversion performs no forward optical evaluation. The original generic
arithmetic implementation is reused without alteration.
"""
from fractions import Fraction as F

from .affine_validated_arithmetic import (
    _coercer, _physical_dual, uniform_affine_arithmetic,
    native_output_from_rational_shape,
)
from .constructive_rotor_tolerances import pi_bounds
from .validated_arithmetic import DyadicContext, WidthContext


def broad_shape_box(wedge_sine_upper=F(1, 80)):
    a = F(wedge_sine_upper)
    if not 0 < a <= F(1, 79):
        raise ValueError('Expected the profile or rounding-cover wedge range')
    low = (-a,)*3+(F(13, 10),)*3+(F(50), F(2), -F(5), -F(5), -F(43, 100), -F(43, 100))
    high = (a,)*3+(F(1.8),)*3+(F(200), F(15), F(5), F(5), F(43, 100), F(43, 100))
    center = tuple((lo+hi)/2 for lo, hi in zip(low, high))
    radii = tuple((hi-lo)/2 for lo, hi in zip(low, high))
    return center, radii


def profile_affine_arithmetic_certificate(*, bits=192):
    center, radii = broad_shape_box()
    step = (F(7, 10**6),)*3+(F(0),)*5+(F(7, 10**5),)*2+(F(0),)*2
    proof = uniform_affine_arithmetic(center, radii, F(1),
        shape_step_radii=step,
        midpoint_phase_radian_step_radii=(F(0),)*3,
        frequency_step_radii=(F(0),)*3, bits=bits)
    proof.update(full_native_hardware_prior_enclosed=True,
        free_hardware_and_rotors_held_fixed=True,
        affine_LP_corrected_coordinates=('A1', 'A2', 'A3', 'px', 'py'),
        no_native_output_rounding_claim_in_affine_bound=True)
    return proof


def clipped_angle_midpoint(interval, native_cap):
    """Choose a rational native angle in its certified inverse-sine interval.

    If an angle interval intersects the native prior, clipping its midpoint
    stays in that intersection. Hence the error is bounded by the interval
    width, even when the true angle lies exactly at a native endpoint.
    """
    cap = F(native_cap)
    if cap <= 0 or interval.lower > cap or interval.upper < -cap:
        raise ValueError('Inverse-sine enclosure misses the native angle prior')
    result = min(cap, max(-cap, interval.midpoint))
    assert interval.lower <= result <= interval.upper
    return result


def profile_native_output(shape, speeds, midpoint_turns, *, bits=192, steps=96):
    """Callable rational native output with explicit prior-boundary handling.

    This does not evaluate optics. The native angle intersections and the
    exact non-angle prior bounds are checked. A native beam input always
    passes the intersection gate; an input outside it is refused.
    """
    beta = tuple(map(F, shape))
    N = tuple(map(F, speeds))
    turns = tuple(map(F, midpoint_turns))
    if len(beta) != 12 or len(N) != 3 or len(turns) != 3:
        raise ValueError('Expected twelve shape coordinates and three rotors')
    center, radii = broad_shape_box()
    if any(not c-r <= x <= c+r for x, c, r in zip(beta, center, radii)):
        raise ValueError('Shape leaves the certified profile box')
    if any(not F(1.3) <= x <= F(1.8) for x in beta[3:6]):
        raise ValueError('Glass coordinate leaves the stored native prior')
    if any(abs(n) > F(7, 2) for n in N):
        raise ValueError('Speed leaves the native prior')
    raw = native_output_from_rational_shape(beta, N, turns, F(1), bits=bits, steps=steps)
    output = list(raw['native_parameters'])
    for index, interval in zip(range(3, 6), raw['wedge_degree_intervals']):
        output[index] = clipped_angle_midpoint(interval, F(18))
    for index, interval in zip(range(14, 16), raw['beam_degree_intervals']):
        output[index] = clipped_angle_midpoint(interval, F(25))
    for index in range(6, 9):
        phase = output[index]
        phase -= 360*((phase+180)//360)
        if abs(phase) > 18:
            raise ValueError('Exact phase representative leaves the native phase prior')
        output[index] = phase
    return dict(native_parameters=tuple(output),
        inverse_sine_degree_error_upper=raw['inverse_sine_degree_error_upper'],
        native_prior_membership_checked=True,
        rational_angle_output_clipped_within_certified_inverse_interval=True,
        physical_phase_unchanged_modulo_full_turn=True,
        other_coordinates_exact_rational=True,
        later_binary64_conversion_not_covered=True,
        optical_record_evaluations=0)


def profile_native_output_certificate(*, bits=192, steps=96):
    """Uniform rounding transfer on an enlarged full-prior physical box.

    Unlike the earlier local theorem, candidates may be at the native
    boundary. Clipped degree outputs remain native; an enlarged wedge box
    encloses the path from stored sine coordinates to rounded angles.
    """
    ctx = WidthContext(bits)
    sine, cosine = ctx.sincos()
    degree_error = max(F(60, 2**steps), 240*max(sine.width, cosine.width))+2*ctx.quantum
    sine_error = degree_error*pi_bounds()[1]/180
    assert F(1, 80)+sine_error < F(1, 79)
    exact = DyadicContext(bits)
    native_beam_sine, _ = exact.sincos_turns(F(25, 360))
    assert native_beam_sine.upper < F(43, 100)
    center, radii = broad_shape_box(F(1, 79))
    shape = [exact.interval(c-r, c+r) for c, r in zip(center, radii)]
    states = [exact.interval(-1, 1)]*3
    coerce = _coercer(exact)
    gradients = []
    shape_error = (sine_error,)*3+(F(0),)*7+(sine_error,)*2
    for axis in range(2):
        output = _physical_dual(shape, states, F(1), axis, coerce)
        gradients.append(tuple(max(abs(v.lower), abs(v.upper)) for v in output.d[:12]))
    bound = max(sum((g*e for g, e in zip(row, shape_error)), F(0)) for row in gradients)
    return dict(bits=bits, inverse_sine_bisection_steps=steps,
        inverse_sine_degree_error_upper=degree_error,
        shape_coordinate_rounding_error=shape_error,
        rounded_path_shape_center=center, rounded_path_shape_radii=radii,
        gradient_absolute_upper=tuple(gradients),
        output_record_error_upper=bound,
        native_beam_sine_upper=native_beam_sine.upper,
        candidate_shape_wedge_sine_upper=F(1, 80),
        rounding_cover_wedge_sine_upper=F(1, 79),
        beam_degree_clipping_preserves_native_prior=True,
        output_inverse_sine_interval_intersection_gate_required=True,
        fixed_exact_rational_frequency_and_phase=True,
        inner_half_box_assumption_used=False,
        optical_record_evaluations=0)
