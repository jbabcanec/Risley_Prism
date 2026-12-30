"""Finite arithmetic for the certified local Prony/VarPro/phase stages.

The conditioning constants below are INPUT CONTRACTS proved in the rotor
entry/refinement work. This module proves the arithmetic implications and
supplies exact rational kernels. It does not prove blind basin entry and
does not evaluate an optical record in its controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

from .validated_arithmetic import DyadicContext,WidthContext,rational


@dataclass(frozen=True)
class RationalComplex:
    real: F
    imag: F=F(0)
    def __post_init__(self):
        object.__setattr__(self,'real',rational(self.real))
        object.__setattr__(self,'imag',rational(self.imag))
    def __add__(self,value):
        value=complex_rational(value)
        return RationalComplex(self.real+value.real,self.imag+value.imag)
    __radd__=__add__
    def __neg__(self):return RationalComplex(-self.real,-self.imag)
    def __sub__(self,value):return self+-complex_rational(value)
    def __rsub__(self,value):return complex_rational(value)+-self
    def __mul__(self,value):
        value=complex_rational(value)
        return RationalComplex(self.real*value.real-self.imag*value.imag,
                               self.real*value.imag+self.imag*value.real)
    __rmul__=__mul__
    def __truediv__(self,value):
        value=complex_rational(value);den=value.norm_squared()
        if not den:raise ZeroDivisionError('Exact complex denominator is zero')
        result=self*value.conjugate()
        return RationalComplex(result.real/den,result.imag/den)
    def __rtruediv__(self,value):return complex_rational(value)/self
    def conjugate(self):return RationalComplex(self.real,-self.imag)
    def norm_squared(self):return self.real*self.real+self.imag*self.imag


def complex_rational(value):
    if isinstance(value,RationalComplex):return value
    if isinstance(value,(tuple,list)) and len(value)==2:return RationalComplex(*value)
    return RationalComplex(value)


def exact_complex_solve(matrix,rhs):
    n=len(matrix)
    if n<1 or len(rhs)!=n or any(len(row)!=n for row in matrix):
        raise ValueError('Expected a nonempty square exact complex system')
    H=[[complex_rational(x) for x in row]+[complex_rational(b)] for row,b in zip(matrix,rhs)]
    for k in range(n):
        pivot=next((j for j in range(k,n) if H[j][k].norm_squared()),None)
        if pivot is None:raise ValueError('Singular exact complex system')
        H[k],H[pivot]=H[pivot],H[k]
        value=H[k][k];H[k]=[v/value for v in H[k]]
        for i in range(k+1,n):
            value=H[i][k]
            if value.norm_squared():H[i]=[a-value*b for a,b in zip(H[i],H[k])]
    answer=[RationalComplex(0)]*n
    for i in reversed(range(n)):
        answer[i]=H[i][-1]-sum((H[i][j]*answer[j] for j in range(i+1,n)),RationalComplex(0))
    return answer


def _matvec(matrix,vector):
    return [sum((a*b for a,b in zip(row,vector)),RationalComplex(0)) for row in matrix]


def _adjoint_apply(matrix,vector):
    n=len(matrix)
    return [sum((row[j].conjugate()*v for row,v in zip(matrix,vector)),RationalComplex(0))/n
            for j in range(len(matrix[0]))]


def exact_varpro_frequency_step(matrix,derivatives,centered_normalized_data):
    """Exact rational full variable-projection GN step in three frequencies.

    Matrix columns are unnormalized complex exponentials; inner products use
    the sample mean. The input data are EXACTLY demeaned and divided by
    epsilon. Derivatives correspond to the same centered-time phase gauge.
    Returned step is added to the current frequencies. It is subsequently
    rounded once to a dyadic point by the caller.
    """
    A=[[complex_rational(x) for x in row] for row in matrix]
    derivatives=[[[complex_rational(x) for x in row] for row in d] for d in derivatives]
    b=list(map(complex_rational,centered_normalized_data));n=len(A)
    if not n or len(b)!=n or len(derivatives)!=3:
        raise ValueError('Expected data and three derivative designs')
    m=len(A[0])
    if (not m or any(len(row)!=m for row in A)
            or any(len(d)!=n or any(len(row)!=m for row in d) for d in derivatives)):
        raise ValueError('Inconsistent design dimensions')
    gram=[_adjoint_apply(A,[row[j] for row in A]) for j in range(m)]
    gram=[list(row) for row in zip(*gram)]
    coef=exact_complex_solve(gram,_adjoint_apply(A,b))
    fitted=_matvec(A,coef);residual=[y-f for y,f in zip(b,fitted)]
    J=[]
    for derivative in derivatives:
        c=_matvec(derivative,coef)
        first=exact_complex_solve(gram,_adjoint_apply(A,c))
        second=exact_complex_solve(gram,_adjoint_apply(derivative,residual))
        projected=_matvec(A,[a-b for a,b in zip(first,second)])
        # r=(I-P)y: J=-Q A_j c - A^{dagger*} A_j^* r.
        J.append([-a+b for a,b in zip(c,projected)])
    hessian=[[sum((a.conjugate()*b for a,b in zip(J[i],J[j])),RationalComplex(0)).real/n
              for j in range(3)] for i in range(3)]
    gradient=[sum((a.conjugate()*b for a,b in zip(column,residual)),RationalComplex(0)).real/n
              for column in J]
    solved=exact_complex_solve(hessian,[-v for v in gradient])
    if any(v.imag for v in solved):raise ArithmeticError('Real GN system acquired imaginary part')
    return [v.real for v in solved],dict(coefficients=coef,residual=residual,jacobian_columns=J,
                                       real_gram=hessian,real_gradient=gradient)


def exact_prony_coefficients(samples,epsilon):
    """Seven stride24 samples, normalized3x3 Hankel solve, no root approximation."""
    if len(samples)!=7 or rational(epsilon)<=0:raise ValueError('Expected seven samples and positive scale')
    samples=list(map(complex_rational,samples));epsilon=rational(epsilon)
    d=[(b-a)/epsilon for a,b in zip(samples,samples[1:])]
    return exact_complex_solve([[d[i+j] for j in range(3)] for i in range(3)],[-d[i+3] for i in range(3)])


def demean_normalize_exact(samples,epsilon):
    values=list(map(complex_rational,samples));epsilon=rational(epsilon)
    if not values or epsilon<=0:raise ValueError('Nonempty record and positive scale required')
    mean=sum(values,RationalComplex(0))/len(values)
    return [(value-mean)/epsilon for value in values]


def spectral_design_midpoints(speeds,midpoint_phases_turns,*,bits=384):
    """Rational midpoint129-column Fourier design and its three derivatives.

    This computes design geometry only, not optical positions. Centered phase
    coordinates remain independent during frequency differentiation.
    """
    if len(speeds)!=3 or len(midpoint_phases_turns)!=3:
        raise ValueError('Expected three speeds and midpoint phases')
    speeds=list(map(rational,speeds));phases=list(map(rational,midpoint_phases_turns))
    labels=[m for m in product(range(-4,5),repeat=3) if sum(map(abs,m))<=4]
    ctx=DyadicContext(bits);pi=ctx.pi();matrix=[];derivatives=[[],[],[]]
    for k in range(200):
        tau=F(2*k-199,40);row=[];drows=[[],[],[]]
        for m in labels:
            turns=sum((F(mi)*(ni*tau+ph) for mi,ni,ph in zip(m,speeds,phases)),F(0))
            sine,cosine=ctx.sincos_turns(turns)
            row.append(RationalComplex(cosine.midpoint,sine.midpoint))
            for j in range(3):
                factor=2*pi*(tau*m[j])
                drows[j].append(RationalComplex((-factor*sine).midpoint,(factor*cosine).midpoint))
        matrix.append(row)
        for j in range(3):derivatives[j].append(drows[j])
    return matrix,derivatives,labels


def cubic_newton_steps(coefficients,initial,*,steps=6,bits=384):
    """Finite exact-rational Newton with one dyadic rounding per coordinate.

    Certified input contract: root separation>=1.5; root moduli<=1.1;
    |p1|,|p2|<=4; initial distance to selected root<=.001. The external
    rotor proof supplies that initial chart. No truth parameter is read.
    """
    if len(coefficients)!=3 or not isinstance(steps,int) or steps<0:
        raise ValueError('Expected three monic cubic coefficients and finite steps')
    p0,p1,p2=map(complex_rational,coefficients)
    x=complex_rational(initial);context=DyadicContext(bits)
    for _ in range(steps):
        value=((x+p2)*x+p1)*x+p0
        derivative=(3*x+2*p2)*x+p1
        update=x-value/derivative
        x=RationalComplex(context.interval(update.real).lower,context.interval(update.imag).lower)
    return x


def atan_small_interval(ratio,*,bits=384):
    """Validated arctangent for exact rational |ratio|<=1/2."""
    ratio=rational(ratio)
    if abs(ratio)>F(1,2):raise ValueError('Arctangent input leaves the certified small chart')
    context=DyadicContext(bits);x=context.interval(ratio)
    square=x*x;term=x;result=x;j=0
    while F(3,4)**(2*j+3)/(2*j+3)>context.quantum:
        j+=1;term=-term*square
        result=result+term/(2*j+1)
    return result+context.interval(-context.quantum,context.quantum)


def _atan_width(bits):
    context=WidthContext(bits);x=context.input(F(-1,2),F(1,2));square=x*x
    term=x;result=x;j=0
    while F(3,4)**(2*j+3)/(2*j+3)>context.quantum:
        j+=1;term=-term*square;result=result+term/(2*j+1)
    return result.width+2*context.quantum,j


def small_chart_phase_interval(coefficient,*,bits=384):
    value=complex_rational(coefficient)
    if value.real<=0:raise ValueError('Coefficient sign/phase chart must have positive real part')
    return atan_small_interval(value.imag/value.real,bits=bits)


def rotated_phase_interval(coefficient,rotation_turns,*,sign=1,bits=384):
    """Validated phase after a known unit rotation and fixed sign branch."""
    if sign not in (-1,1):raise ValueError('Expected a fixed coefficient sign branch')
    value=complex_rational(coefficient);ctx=DyadicContext(bits)
    sine,cosine=ctx.sincos_turns(rotation_turns)
    real=sign*(value.real*cosine-value.imag*sine)
    imag=sign*(value.real*sine+value.imag*cosine)
    if real.lower<=0:raise ValueError('Rotated phase chart is not certified')
    ratio=imag/real
    left=atan_small_interval(ratio.lower,bits=bits)
    right=atan_small_interval(ratio.upper,bits=bits)
    return ctx.interval(left.lower,right.upper)


def frequency_from_prony_root(root,witness_speed,*,bits=384):
    """Decode the selected stride24 alias in its supplied witness window."""
    witness_speed=rational(witness_speed);stride_time=F(6,5);ctx=DyadicContext(bits)
    offset=rotated_phase_interval(root,-witness_speed*stride_time,bits=bits)
    return ctx.interval(witness_speed)+offset/(2*ctx.pi()*stride_time)


def original_phase_interval(centered_coefficient,speed,*,chart_phase_turns=0,sign=1,bits=384):
    """Undo both the time-center and any supplied Fourier-column phase gauge."""
    rotation=rational(chart_phase_turns)-rational(speed)*F(199,40)
    return rotated_phase_interval(centered_coefficient,rotation,sign=sign,bits=bits)


def phase_turns_point(phase_radians,*,bits=384):
    """Store a phase as an endpoint dyadic rational number of turns."""
    ctx=DyadicContext(bits)
    if phase_radians.context.bits!=bits:raise ValueError('Mixed phase precision')
    turns=phase_radians/(2*ctx.pi())
    return turns.lower


def midpoint_phase_turns(origin_phase_turns,speed):
    """Exact rational gauge change, with no additional rounding error."""
    return rational(origin_phase_turns)+rational(speed)*F(199,40)


def phase_degrees_exact(phase_turns):
    return 360*rational(phase_turns)


def rotor_arithmetic_certificate(epsilon,*,bits=384,record_arithmetic_error=F(0)):
    """Explicit arithmetic errors conditional on the independently proved chart.

    Contracts: centered normalized data RMS<=32; ||A||<=2;
    sigma_min(A)>=.99478; ||A_j||<=512; full VarPro sigma_min(J)>=1;
    Prony ||H^-1||<=1, coefficient norm<=8, root separation>=1.5 and
    moduli<=1.1; selected fundamental normalized amplitude>=3.999 and
    phase in[-17,17] degrees after its fixed sign branch.

    All matrix operations/solves are exact rational. Only interval-midpoint
    trigonometry/input approximation and final dyadic rounding contribute.
    The powers-of-two error ledger is deliberately conservative; inequalities
    are verified as exact rational arithmetic below.
    """
    epsilon,record_arithmetic_error=map(rational,(epsilon,record_arithmetic_error))
    if epsilon<=0 or record_arithmetic_error<0:raise ValueError('Invalid scale or input arithmetic allowance')
    ctx=WidthContext(bits);s,c=ctx.sincos();q=ctx.quantum;w=max(s.width,c.width)
    # sqrt129<12; complex components cost<2; derivative factors are <=160.
    # 2^20 dominates every elementary design/derivative norm conversion.
    rho=2**20*max(w,q/epsilon,record_arithmetic_error/epsilon)
    if rho>F(1,2**60):raise ValueError('Precision does not satisfy the conservative matrix perturbation chart')
    # Explicit norm propagation for S=(A*A)^-1, c=S A*b, r=b-Ac,
    # J_j=-A_j c+A S(A*A_j c-A_j*r). See proof note for intermediate bounds.
    assert 40*64+4*35 < 2**12
    assert 1+64+3*2**12 < 2**14
    assert 64+513*2**12 < 2**22
    assert 2**15+3*2**22 < 2**24
    assert 40*2**16+4*2**24 < 2**27
    assert 32+513*2**14 < 2**24
    assert 40*2**14+4*2**24 < 2**27
    assert 2**22+2**18+3*2**28 < 2**30
    assert (2**20+1)*2**31 < 2**52
    assert 32*2**31+(2**19+1)*2**14 < 2**37
    assert 2**53*2**24+2*2**37 < 2**78
    coefficient_error=2**12*rho
    frequency_step=2**78*rho+2*q
    # Perturbed Prony solve: ||dp||<=2*(4+6*8)*rho <128rho.
    prony_coeff=128*rho
    prony_root_input=16*prony_coeff
    assert prony_root_input<F(1,10000)
    assert F(3,2)-2*prony_root_input>F(149,100)
    assert F(11,10)+prony_root_input<F(111,100)
    assert 4+prony_coeff<F(401,100)
    # These slightly expanded computed-polynomial bounds imply |p'|>2
    # throughout a .001 root disk and |p''|<21. Hence Newton error<=6e².
    assert F(149,100)**2-21*F(1,1000)>2
    assert 6*F(1111,1000)+2*F(401,100)<21
    error=F(1,1000)
    for _ in range(6):error=6*error*error+2*q
    prony_root=prony_root_input+error
    # A small-chart frequency readout divides phase by2*pi*(6/5)>7.
    # The extra2^20q covers pi, reference-node rotation and scalar output.
    prony_frequency=4*prony_root+2**20*q
    atan_width,atan_terms=_atan_width(bits)
    assert 16*w+atan_width+32*q <= 2**20*q
    # Undoing the centered-time phase uses one more unit complex rotation.
    # Coefficient norm<=20 and two component widths give the64*w allowance.
    # Cover the validated division by2*pi and endpoint storage in turns too.
    # Multiplication by360 for native degrees, and the midpoint gauge change,
    # are exact rational operations. The loose factor2 also covers interval
    # endpoint rather than midpoint output for every preceding phase step.
    phase_error=2*coefficient_error+256*w+4*atan_width+256*q
    return dict(bits=bits,epsilon=epsilon,quantum=q,trig_width=w,primitive_matrix_error_radius=rho,
                normalized_coefficient_error_bound=coefficient_error,
                frequency_GN_step_error_bound=frequency_step,
                prony_coefficient_error_bound=prony_coeff,prony_root_error_bound=prony_root,
                prony_frequency_error_bound=prony_frequency,
                phase_readout_error_bound=phase_error,atan_interval_width=atan_width,atan_terms=atan_terms,
                phase_error_includes_radians_to_stored_turns=True,
                native_phase_degrees_from_turns_exact=True,
                cubic_newton_iterations=6,cubic_newton_final_iteration_error=error,
                required_conditioning_contracts=dict(centered_normalized_data_RMS_upper=32,design_norm_upper=2,
                    design_min_singular_lower='0.99478',design_derivative_norm_upper=512,
                    full_varpro_min_singular_lower=1,prony_inverse_norm_upper=1,
                    prony_root_separation_lower='1.5',prony_root_modulus_upper='1.1',
                    prony_witness_initial_root_distance_upper='0.0009',
                    selected_fundamental_amplitude_lower='3.999'),
                exact_rational_matrix_operations=True,optical_record_evaluations=0,
                rotor_conditioning_proved_here=False)
