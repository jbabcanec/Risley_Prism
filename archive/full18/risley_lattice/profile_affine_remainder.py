"""Uniform local affine remainder after a global physical feature profile.

The calculation covers a whole hardware box and every rotor state. It
never evaluates an optical record. The eventual correction center may be
any physical point in that box; it need not be a known generating point.
"""
from fractions import Fraction as F

from .global_hardware_tail import _axis_with_margins, broad_hardware_box
from .validated_arithmetic import _FormalSeries


def uniform_shape_affine_remainder(shape, step_radii):
    """Bound |F(x+d)-F(x)-DF(x)d| along physical segments in shape.

    At every possible intermediate point x+t*d, the degree-two formal
    coefficient encloses one half of D^2 F(x+t*d)[d,d]. Thus its absolute
    bound is directly the first-order Taylor remainder, with no extra
    factorial. The direction coordinates satisfy |d_i|<=step_radii[i].
    Both segment endpoints and the entire segment must belong to shape.
    Rotor values are fixed along the segment and enclosed in [-1,1].
    """
    if len(shape) != 12 or len(step_radii) != 12:
        raise ValueError('Expected twelve shape intervals and step radii')
    radii = tuple(map(F, step_radii))
    if min(radii) < 0:
        raise ValueError('Step radii must be nonnegative')
    ctx = shape[0].context
    if any(value.context.bits != ctx.bits for value in shape):
        raise ValueError('Mixed interval precision')
    I = ctx.interval
    seeds = [_FormalSeries([value, I(-radius, radius), I(0)])
             for value, radius in zip(shape, radii)]
    prototype = seeds[0]
    rotors = [prototype.constant(I(-1, 1)) for _ in range(3)]
    margins = {}
    outputs = [_axis_with_margins(seeds, rotors, prototype.constant(1),
                                  axis, margins) for axis in range(2)]
    remainders = tuple(max(abs(value.coefficients[2].lower),
                           abs(value.coefficients[2].upper))
                       for value in outputs)
    return dict(
        shape_box=tuple((value.lower, value.upper) for value in shape),
        step_radii=radii,
        per_axis_affine_remainder_upper=remainders,
        maximum_affine_remainder_upper=max(remainders),
        physical_margins=margins,
        minimum_physical_margin=min(margins.values()),
        bits=ctx.bits,
        all_rotor_states_enclosed=True,
        segment_must_stay_in_shape_box=True,
        fixed_rotors_along_correction_required=True,
        known_true_center_required=False,
        optical_record_evaluations=0,
    )


def broad_profile_affine_remainder(*, bits=128):
    """Full hardware prior, |A|<=1/80, with certified small correction steps.

    The source-first theorem separately places a compatible point within
    7e-6 in each wedge sine and 7e-5 in each source coordinate at eta=1e-5.
    This function supplies the physical Taylor bound only; it does not
    assert those localization premises or produce a physical candidate.
    """
    shape = broad_hardware_box(F(1, 80), bits=bits)
    I = shape[0].context.interval
    shape[8] = I(-5, 5)
    shape[9] = I(-5, 5)
    radii = (F(7, 10**6),)*3 + (F(0),)*5 + (F(7, 10**5),)*2 + (F(0),)*2
    result = uniform_shape_affine_remainder(shape, radii)
    result['seven_free_hardware_coordinates_fixed'] = True
    result['source_first_localization_must_be_verified_separately'] = True
    result['full_record_correction_not_executed'] = True
    return result
