"""Bounded diagnostics for releasing the source-first small-wedge proof.

Only complete parameter boxes are evaluated. Effective axis wedges absorb
the rotor factors, so no optical sample, record or inverse fit is created.
"""
from fractions import Fraction as F

from .affine_validated_arithmetic import ArithmeticDual
from .direct_feature_contraction import axis_defect_box
from .global_hardware_tail import _axis_with_margins
from .physical_feature_bounds import DualSeries
from .source_first_contraction import source_first_axis_bound
from .validated_arithmetic import Dyadic, DyadicContext


def effective_radial_defect(geometry_box, beam_sine_box, wedge_sine_upper, *, bits=96):
    """Bound D_A(F-P1) by the direct radial Hessian integral.

    Write a_i=A_i*u_i and evaluate the physical axis at rotor factors one.
    Its actual A derivative is u_i*F_{a_i}. For each fixed rotor state,
    F_{a_i}(a)-F_{a_i}(0)=integral_0^1 sum_j F_{a_i a_j}(t*a)*a_j dt.
    An independent direction interval encloses every a_j, while the base
    box encloses every t*a. Differentiating a first-order directional series
    therefore bounds this integral, without the extra derivative terms
    incurred by differentiating a second-order wedge Taylor remainder.
    """
    a = F(wedge_sine_upper)
    if not 0 < a < 1 or len(geometry_box) != 5:
        raise ValueError('Expected a positive wedge bound and five geometry intervals')
    ctx = DyadicContext(bits)
    I = ctx.interval
    geometry = [I(*pair) for pair in geometry_box]
    sigma = I(*beam_sine_box)
    shape = [I(-a, a)]*3+geometry+[I(-5, 5), I(0), sigma, I(0)]
    coerce = lambda v: v if isinstance(v, Dyadic) else I(v)
    constant = lambda v: ArithmeticDual.constant(v, 4, coerce)
    indices = (0, 1, 2, 8)
    base = [ArithmeticDual.parameter(v, indices.index(i), 4, coerce)
            if i in indices else constant(v) for i, v in enumerate(shape)]
    zero = constant(0)
    seeds = [DualSeries([v, constant(I(-a, a)) if i < 3 else zero])
             for i, v in enumerate(base)]
    one = seeds[0].constant(1)
    margins = {}
    value = _axis_with_margins(seeds, [one]*3, one, 0, margins)
    absolute = lambda v: max(abs(v.lower), abs(v.upper))
    radial = tuple(absolute(v) for v in value.coefficients[1].d)
    actual_gradient = tuple((v.lower, v.upper) for v in value.coefficients[0].d)
    return dict(wedge_sine_upper=a,
        wedge_derivative_linear_defect_upper=radial[:3],
        source_derivative_from_constant_one_defect_upper=radial[3],
        full_effective_wedge_and_source_derivative_intervals=actual_gradient,
        minimum_physical_margin=min(margins.values()),
        direct_radial_Hessian_integral=True,
        all_rotor_states_absorbed_in_effective_wedges=True,
        optical_record_evaluations=0)


def compare_source_first_bounds(geometry_box, beam_sine_box, wedge_sine_upper, *, bits=96):
    """Compare the old tau-remainder derivative against the radial bound.

    The source derivative remainder retains its already-proved second-order
    bound; only the three wedge derivative bounds are replaced if tighter.
    """
    old = axis_defect_box(geometry_box, beam_sine_box, wedge_sine_upper, bits=bits)
    direct = effective_radial_defect(geometry_box, beam_sine_box, wedge_sine_upper, bits=bits)
    replacement = dict(old)
    replacement['physical_derivative_remainder'] = tuple(min(a, b) for a, b in
        zip(old['physical_derivative_remainder'][:3], direct['wedge_derivative_linear_defect_upper']))+(old['physical_derivative_remainder'][3],)
    output = dict(geometry_box=geometry_box, beam_sine_box=beam_sine_box,
        wedge_sine_upper=F(wedge_sine_upper), old_axis=old,
        direct_radial_certificate=direct, replaced_axis=replacement,
        optical_record_evaluations=0)
    for name, axis in (('old_source_first', old), ('radial_source_first', replacement)):
        try:
            output[name] = source_first_axis_bound(axis)
        except ValueError as exc:
            output[name] = dict(source_first_bound_available=False, reason=str(exc))
    return output
