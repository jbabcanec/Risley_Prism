"""Validated values/Jacobians for a physical affine compatibility program.

The uniform control evaluates a whole parameter box and all rotor states;
it does not evaluate an optical observation. The callable record kernel is
for subsequent authorized use. Phase updates use rational midpoint TURNS,
so both storage and the frequency/phase gauge change stay exact rational.
"""
from fractions import Fraction as F

from .validated_arithmetic import (Dyadic, DyadicContext, WidthContext,
                                   WidthNumber, physical_axis_formula)
from .constructive_rotor_tolerances import pi_bounds, MID_TIME


class ArithmeticDual:
    """First-order forward AD over either dyadic intervals or width bounds."""
    def __init__(self, value, derivatives, coerce):
        self.v, self.d, self.coerce = value, tuple(derivatives), coerce

    @classmethod
    def constant(cls, value, dimension, coerce):
        return cls(coerce(value), (coerce(0),)*dimension, coerce)

    @classmethod
    def parameter(cls, value, index, dimension, coerce):
        return cls(coerce(value), tuple(coerce(int(j==index)) for j in range(dimension)), coerce)

    @property
    def lower(self):
        return self.v.domain.lower-self.v.width if isinstance(self.v, WidthNumber) else self.v.lower

    def cast(self, value):
        if isinstance(value, ArithmeticDual):
            if len(value.d) != len(self.d):
                raise ValueError('Different derivative dimensions')
            return value
        return self.constant(value,len(self.d),self.coerce)

    def __add__(self,value):
        value=self.cast(value)
        return ArithmeticDual(self.v+value.v,[a+b for a,b in zip(self.d,value.d)],self.coerce)
    __radd__=__add__
    def __neg__(self):return ArithmeticDual(-self.v,[-a for a in self.d],self.coerce)
    def __sub__(self,value):return self+-self.cast(value)
    def __rsub__(self,value):return self.cast(value)+-self
    def __mul__(self,value):
        value=self.cast(value)
        return ArithmeticDual(self.v*value.v,
            [a*value.v+self.v*b for a,b in zip(self.d,value.d)],self.coerce)
    __rmul__=__mul__
    def reciprocal(self):
        inverse=1/self.v
        return ArithmeticDual(inverse,[-a*inverse*inverse for a in self.d],self.coerce)
    def __truediv__(self,value):return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value):return self.cast(value)*self.reciprocal()
    def sqrt(self):
        root=self.v.sqrt()
        return ArithmeticDual(root,[a/(2*root) for a in self.d],self.coerce)


def _coercer(context):
    value_type=WidthNumber if isinstance(context,WidthContext) else Dyadic
    make=context.constant if value_type is WidthNumber else context.interval
    return lambda value: value if isinstance(value,value_type) else make(value)


def _physical_dual(shape,states,epsilon,axis,coerce):
    beta=[ArithmeticDual.parameter(v,j,15,coerce) for j,v in enumerate(shape)]
    u=[ArithmeticDual.parameter(v,12+j,15,coerce) for j,v in enumerate(states)]
    return physical_axis_formula(beta,u,F(epsilon),axis)


def uniform_affine_arithmetic(center,radii,epsilon,*,shape_step_radii,
                              midpoint_phase_radian_step_radii,
                              frequency_step_radii,bits=192):
    """Uniform executed-affine error, including value and every gradient.

    Reference shapes may be any exact rational points in center+/-radii.
    Rotor frequencies and midpoint turns are exact rational stored values.
    The affine surrogate uses interval midpoints, also exact rationals.
    For each row its uniform error is at most
    value_width + sum_j derivative_width_j*step_radius_j.
    This conservative bound avoids any half-width convention dependency.
    """
    c,r,step=tuple(map(F,center)),tuple(map(F,radii)),tuple(map(F,shape_step_radii))
    phase,freq=tuple(map(F,midpoint_phase_radian_step_radii)),tuple(map(F,frequency_step_radii))
    ep=F(epsilon)
    if len(c)!=12 or len(r)!=12 or len(step)!=12 or len(phase)!=3 or len(freq)!=3:
        raise ValueError('Expected twelve shape and three rotor coordinates')
    if min(r+step+phase+freq)<0 or not 0<ep<=1:
        raise ValueError('Invalid nonnegative radii or wedge scale')
    ctx=WidthContext(bits);coerce=_coercer(ctx)
    sine,cosine=ctx.sincos()
    tw=max(sine.width,cosine.width)
    states=[ctx.input(-1,1,width=tw) for _ in range(3)]
    tangents=[ctx.input(-1,1,width=tw) for _ in range(3)]
    beta=[ctx.input(v-w,v+w) for v,w in zip(c,r)]
    pi=ctx.input(*pi_bounds(),width=3*ctx.quantum)
    tau=ctx.input(-MID_TIME,MID_TIME)
    turn_radii=tuple(p/(2*pi_bounds()[0]) for p in phase)
    error_radii=step+turn_radii+freq
    rows=[]
    for axis in range(2):
        out=_physical_dual(beta,states,ep,axis,coerce)
        turn_derivatives=[out.d[12+j]*tangents[j]*2*pi for j in range(3)]
        derivatives=out.d[:12]+tuple(turn_derivatives)+tuple(v*tau for v in turn_derivatives)
        widths=tuple(v.width for v in derivatives)
        err=out.v.width+sum((w*a for w,a in zip(widths,error_radii)),F(0))
        rows.append(dict(value_interval_width=out.v.width,derivative_interval_widths=widths,
                         uniform_affine_error=err))
    return dict(bits=bits,epsilon=ep,reference_shape_center=c,reference_shape_radii=r,
                step_radii_beta_turns_frequency=error_radii,axes=rows,
                effective_radian_step_radii=tuple(2*pi_bounds()[1]*v for v in turn_radii),
                maximum_uniform_affine_error=max(row['uniform_affine_error'] for row in rows),
                phase_storage='exact rational midpoint turns',
                phase_turn_radius_encloses_supplied_radian_radius=True,
                arithmetic='dyadic integer interval AD with uniform width propagation',
                operation_counts=ctx.operations,optical_record_evaluations=0,
                numerical_linear_program_executed=False)


def physical_affine_record_enclosure(shape,speeds,midpoint_turns,epsilon,*,bits=192):
    """Callable exact-model value/Jacobian enclosure on native200 times.

    This evaluates optics only when explicitly called. It is not called by
    the controls. Rows are time-major x,y; columns are beta12,midpoint turns3,
    frequencyHz3. It never receives or needs unknown true parameters.
    """
    shape=tuple(map(F,shape));speeds=tuple(map(F,speeds));turns=tuple(map(F,midpoint_turns))
    if len(shape)!=12 or len(speeds)!=3 or len(turns)!=3:
        raise ValueError('Invalid shape or rotor dimensions')
    ctx=DyadicContext(bits);coerce=_coercer(ctx);pi=ctx.pi()
    beta=[ctx.interval(v) for v in shape]
    values=[];jacobian=[]
    for k in range(200):
        tau=F(k,20)-MID_TIME
        sc=[ctx.sincos_turns(p+f*tau) for p,f in zip(turns,speeds)]
        for axis in range(2):
            states=[v[1-axis] for v in sc]
            tangents=[-v[0] if axis==0 else v[1] for v in sc]
            out=_physical_dual(beta,states,F(epsilon),axis,coerce)
            phase=[out.d[12+j]*tangents[j]*2*pi for j in range(3)]
            row=out.d[:12]+tuple(phase)+tuple(v*tau for v in phase)
            values.append(out.v);jacobian.append(row)
    return dict(value_intervals=tuple(values),jacobian_intervals=tuple(jacobian),
                reference_shape=shape,reference_speeds=speeds,reference_midpoint_turns=turns,
                midpoint_values=tuple(v.midpoint for v in values),
                midpoint_jacobian=tuple(tuple(v.midpoint for v in row) for row in jacobian),
                arithmetic='outward dyadic interval values and analytic derivatives',
                optical_record_evaluations=1)


def asin_degree_enclosure(sine,*,bits=192,steps=96):
    """Validated inverse sine on[-30,30] degrees, using rational bisection.

    On this interval d(sin(degrees))/d(degrees)>1/120. If an evaluation
    interval contains the target, its width therefore bounds the remaining
    angular uncertainty. No libm inverse trigonometry is used.
    """
    target=F(sine)
    if abs(target)>F(1,2) or not isinstance(steps,int) or steps<1:
        raise ValueError('Expected sine in[-1/2,1/2] and positive iteration count')
    ctx=DyadicContext(bits);lo,hi=F(-30),F(30)
    for _ in range(steps):
        mid=(lo+hi)/2
        value,_=ctx.sincos_turns(mid/360)
        if value.upper<target:
            lo=mid
        elif value.lower>target:
            hi=mid
        else:
            radius=120*value.width
            lo,hi=max(lo,mid-radius),min(hi,mid+radius)
            break
    return ctx.interval(lo,hi)


def native_output_from_rational_shape(shape,speeds,midpoint_turns,epsilon,*,bits=192,steps=96):
    """Round only the five inverse-sine coordinates; retain rational others.

    All native outputs are rational values. This does not imply that a later
    conversion to binary64 retains the same bound. Prior membership and
    physical error bounds are explicit caller checks.
    """
    beta=tuple(map(F,shape));N=tuple(map(F,speeds));turns=tuple(map(F,midpoint_turns));ep=F(epsilon)
    if len(beta)!=12 or len(N)!=3 or len(turns)!=3 or ep<=0:
        raise ValueError('Expected physical shape and three stored rotors')
    wedges=tuple(asin_degree_enclosure(ep*a,bits=bits,steps=steps) for a in beta[:3])
    beams=tuple(asin_degree_enclosure(a,bits=bits,steps=steps) for a in beta[10:12])
    phase=tuple(360*(p-f*MID_TIME) for p,f in zip(turns,N))
    output=N+tuple(v.midpoint for v in wedges)+phase+beta[3:8]+tuple(v.midpoint for v in beams)+beta[8:10]
    return dict(native_parameters=output,wedge_degree_intervals=wedges,beam_degree_intervals=beams,
                inverse_sine_degree_error_upper=max(v.width for v in wedges+beams),
                other_coordinates_exact_rational=True,optical_record_evaluations=0)


def uniform_native_output_error(physical_certificate,*,bits=192,steps=96):
    """Transfer finite inverse-sine rounding through a full-box derivative.

    Candidate shapes lie in the INNER HALF box. Rounded shape coordinates
    must remain in its outer box; the control checks that margin explicitly.
    Frequencies and phases retain exact rational values/gauge conversions.
    """
    ctx=WidthContext(bits);s,c=ctx.sincos()
    trig_width=max(s.width,c.width)
    degree_error=max(F(60,2**steps),240*trig_width)+2*ctx.quantum
    ep=F(physical_certificate['epsilon']);pi_hi=pi_bounds()[1]
    r=tuple(map(F,physical_certificate['radii']))
    shape_error=(degree_error*pi_hi/(180*ep),)*3+(F(0),)*7+(degree_error*pi_hi/180,)*2
    if any(e>rr/2 for e,rr in zip(shape_error,r)):
        raise ValueError('Rounded candidate may leave the certified outer shape box')
    bound=max(sum((F(a)*b for a,b in zip(row[:12],shape_error)),F(0))
              for row in physical_certificate['gradient_absolute_upper'])
    return dict(bits=bits,bisection_steps=steps,inverse_sine_degree_error_upper=degree_error,
                shape_coordinate_rounding_error=shape_error,output_record_error_upper=bound,
                candidate_shape_inner_fraction=F(1,2),rounded_candidate_stays_outer_box=True,
                exact_rational_frequency_and_phase=True,optical_record_evaluations=0)
