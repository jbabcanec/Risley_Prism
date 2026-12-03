"""Conditional source-position readout after source-first wedge recovery.

The wedge coordinates are always v_i=Gxi(0)*Ai. In particular, the Y
source uses Y remainder derivatives divided by X gains. All inputs here
are certified bounds supplied by the physical cover and sampling proof.
No optical record or physical inverse iteration is evaluated.
"""
from fractions import Fraction as F

from .constructive_rotor_tolerances import _sqrt_upper


def clipped_source_readout_bound(x_zero_source_gain_lower,
                                axis_wedge_remainder_derivative,
                                axis_source_coefficient_lower, *,
                                gram_lower=F(18, 25)):
    """Lipschitz bounds in recovered X-scaled wedges and own-axis data.

    For p(v,b)=clip((b-B(A))/S(A),-5,5), S>=m>0,
    ||D_v p|| <= ||P0||*||R_A/Gx(0)||/m and |D_b p|<=1/m.
    The first bound holds almost everywhere, including clipped pieces,
    and therefore globally on the convex wedge rectangle. Its numerator
    is from the chosen axis; its denominator is always from the X axis.
    """
    gain = tuple(map(F, x_zero_source_gain_lower))
    derivative = tuple(map(F, axis_wedge_remainder_derivative))
    m, gamma = map(F, (axis_source_coefficient_lower, gram_lower))
    if (len(gain) != 3 or len(derivative) != 3 or min(gain) <= 0
            or min(derivative) < 0 or min(m, gamma) <= 0):
        raise ValueError('Expected three positive X gains and valid certified bounds')
    k0 = _sqrt_upper(1/gamma)
    remainder_norm = _sqrt_upper(sum(((d/g)**2 for d, g in zip(derivative, gain)), F(0)))
    return dict(
        source_wedge_lipschitz_upper=k0*remainder_norm/m,
        own_axis_record_to_source_gain_upper=k0/m,
        source_coefficient_lower=m,
        chosen_axis_wedge_remainder_over_X_gains_norm_upper=remainder_norm,
        denominator_is_X_zero_source_gain=True,
        source_domain=(-F(5), F(5)),
        requires_same_fixed_free_hardware_and_rotors=True,
        optical_record_evaluations=0,
    )


def conditional_source_errors(x_readout, y_readout, wedge_vector_error, *,
                              x_record_error=0, y_record_error=0,
                              source_execution_error=0):
    """Errors versus a compatible truth in the same hardware/rotor fiber.

    The reconstructed sources are the clipped affine readouts for the
    recovered wedges and observed DC targets. The optional execution error
    bounds each source readout, which must also remain in [-5,5].
    """
    ev, ex, ey, mu = map(F, (wedge_vector_error, x_record_error,
                            y_record_error, source_execution_error))
    if min(ev, ex, ey, mu) < 0:
        raise ValueError('Expected nonnegative wedge, record and execution errors')
    def one(row, eta):
        return (F(row['source_wedge_lipschitz_upper'])*ev
                + F(row['own_axis_record_to_source_gain_upper'])*eta + mu)
    px, py = one(x_readout, ex), one(y_readout, ey)
    return dict(
        native_source_x_error_upper=px,
        native_source_y_error_upper=py,
        native_source_vector_error_upper=_sqrt_upper(px*px+py*py),
        X_scaled_wedge_vector_error_upper=ev,
        native_X_record_RMS_error_upper=ex,
        native_Y_record_RMS_error_upper=ey,
        per_source_execution_error_allowance=mu,
        comparison_requires_same_true_free_hardware_and_rotors=True,
        reconstructed_source_must_remain_in_native_prior=True,
        seven_free_hardware_and_rotor_recovery_supplied=False,
        full_record_compatibility_supplied=False,
        optical_record_evaluations=0,
    )
