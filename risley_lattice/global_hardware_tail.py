"""Uniform finite Taylor surrogates over broad physical hardware boxes.

The input is a BOX, never a sampled optical record. All rotor states are
enclosed simultaneously. Exact-integer dyadic Taylor arithmetic proves the
remainder and every physical branch margin along wedge homotopy tau in[0,1].
No measured Taylor coefficients, inverse feasibility or recovery are implied.
"""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext, _FormalSeries


def _axis_with_margins(shape, rotors, tau, axis, margins):
    """The exact rationalized Snell map, with named positive branch checks."""
    def positive(value, name):
        low = value.coefficients[0].lower
        margins[name] = min(margins.get(name, low), low)
        if low <= 0:
            raise ValueError('Unresolved physical margin: '+name)
        return value

    air = shape[10+axis]
    position = shape[8+axis]+6*air/positive(1-air*air, 'incoming_vertical_squared').sqrt()
    for i, length in enumerate((shape[7], shape[7], shape[6])):
        prefix = str(i+1)+'/'
        n = shape[3+i]
        sine = tau*shape[i]*rotors[i]
        cosine = positive(1-sine*sine, prefix+'face_cosine_squared').sqrt()
        vertical = positive(n*n-air*air, prefix+'glass_vertical_squared').sqrt()
        tg = air/vertical
        q = air*cosine+vertical*sine
        R = positive(1-q*q, prefix+'exit_TIR_margin').sqrt()
        T = positive(vertical*cosine-air*sine, prefix+'internal_normal')
        outgoing = air+(n*n-1)*sine/(T+R)
        positive(q*sine+R*cosine, prefix+'forward_exit_vertical')
        tout = outgoing/positive(1-outgoing*outgoing, prefix+'outgoing_vertical_squared').sqrt()
        slope = sine/cosine
        denominator = positive(1-slope*tg, prefix+'propagation_denominator')
        position = (position+3*tg)*(1-slope*tout)/denominator+length*tout
        air = outgoing
    return position


def broad_hardware_box(wedge_sine_upper=F(1,80), *, bits=128):
    """Full glass/geometry/source/beam prior; explicitly restricted wedges.

    Beam sines are enclosed by +/-43/100, an outer bound for +/-25 degrees.
    Source positions are +/-10. Wedge sign and nonzero magnitude are free.
    """
    a = F(wedge_sine_upper)
    if not 0 < a < 1:
        raise ValueError('Expected a positive wedge sine bound below one')
    I = DyadicContext(bits).interval
    # Include the repository's literal binary64 upper endpoint as well as
    # the mathematical decimal 1.8. The lower decimal encloses float(1.3).
    return ([I(-a,a)]*3+[I(F(13,10),F(1.8))]*3+
            [I(50,200),I(2,15)]+[I(-10,10)]*2+[I(-F(43,100),F(43,100))]*2)


def normal_observable_box(linears, *, source_upper=10, bits=128):
    """Full normal-beam hardware conditioned on three leading coefficients.

    Wedge sines are l_i/[(n_i-1)L_i], where L includes downstream glass
    thickness. Exact interval arithmetic encloses this dependent family.
    The coefficients supplied here are physical Taylor quantities, not
    observed spectral amplitudes. Sources are unrestricted within the bound.
    """
    if len(linears) != 3:
        raise ValueError('Expected three exact scalars or endpoint pairs')
    I = DyadicContext(bits).interval
    n = [I(F(13,10),F(1.8)) for _ in range(3)]
    d, g = I(50,200), I(2,15)
    L = (d+2*g+3/n[1]+3/n[2],d+g+3/n[2],d)
    ell = [I(*v) if isinstance(v,(tuple,list)) else I(F(v)) for v in linears]
    a = [v/((ni-1)*lever) for v,ni,lever in zip(ell,n,L)]
    return a+n+[d,g]+[I(-F(source_upper),F(source_upper))]*2+[I(0)]*2


def uniform_hardware_tail(shape, *, polynomial_degree=6):
    """Bound F-P_degree for every shape/rotor point in the supplied box.

    A formal series centered at an interval tau0 in[0,1] encloses each
    derivative/(factorial) at every homotopy point. Its degree+1 coefficient
    therefore bounds Taylor's integral remainder at tau=1. Multiplying all
    wedge sines by tau makes the degree-j coefficient homogeneous of rotor
    degree j. Physical margins are checked on the entire homotopy.
    """
    if len(shape) != 12 or not isinstance(polynomial_degree,int) or polynomial_degree < 0:
        raise ValueError('Expected twelve intervals and a nonnegative degree')
    ctx = shape[0].context
    if any(x.context.bits != ctx.bits for x in shape):
        raise ValueError('Mixed interval precision')
    I = ctx.interval
    order = polynomial_degree+1
    tau = _FormalSeries([I(0,1),I(1)]+[I(0)]*(order-1))
    p = _FormalSeries([I(0)]*(order+1))
    s = [p.constant(x) for x in shape]
    rotors = [p.constant(I(-1,1)) for _ in range(3)]
    margins = {}
    values = [_axis_with_margins(s,rotors,tau,axis,margins) for axis in range(2)]
    error = [max(abs(x.coefficients[order].lower),abs(x.coefficients[order].upper)) for x in values]
    return dict(polynomial_degree=polynomial_degree,derivative_order=order,
                shape_box=[(x.lower,x.upper) for x in shape],
                per_axis_remainder_upper=error,maximum_remainder_upper=max(error),
                physical_margins=margins,minimum_physical_margin=min(margins.values()),
                bits=ctx.bits,all_rotor_states_enclosed=True,
                sampled_optical_records=0,near_true_hardware_center_required=False,
                finite_record_coefficient_readout_proved=False,
                inverse_feasibility_or_recovery_proved=False)


def surrogate_compatibility_bound(input_error, true_tail, candidate_tail, *, fit_gap=0):
    """Conditional minimax transfer on the PHYSICAL coefficient manifold.

    The candidate's surrogate residual must be <= the best feasible PHYSICAL
    surrogate residual + fit_gap. An unconstrained polynomial regression
    fit is insufficient: its coefficients need not have a hardware preimage.
    """
    eta, rt, rc, gap = map(F,(input_error,true_tail,candidate_tail,fit_gap))
    if min(eta,rt,rc,gap) < 0:
        raise ValueError('Negative error budget')
    return eta+rt+gap+rc
