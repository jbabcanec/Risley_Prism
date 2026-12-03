"""Exact-integer dyadic evaluation and uniform arithmetic-width certificates.

The uniform control evaluates operation envelopes over parameter/rotor boxes,
never an optical observation record. The callable record evaluator is supplied
for subsequent authorized use. Projection uses exact rational normal equations;
no floating-point linear-solver error is silently assumed away.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import factorial, isqrt


def rational(value):
    return value if isinstance(value, F) else F(value)


def _ceil_div(a, b):
    return -((-a) // b)


class DyadicContext:
    def __init__(self, bits=160):
        if not isinstance(bits, int) or bits < 32:
            raise ValueError("Expected integer precision of at least 32 fractional bits")
        self.bits, self.scale = bits, 1 << bits
        self.quantum = F(1, self.scale)

    def interval(self, low, high=None):
        low, high = rational(low), rational(low if high is None else high)
        if low > high:
            raise ValueError("Reversed interval")
        return Dyadic(self, (low.numerator*self.scale)//low.denominator,
                      _ceil_div(high.numerator*self.scale, high.denominator))

    def pi(self):
        # Machin's identity. The two omitted alternating-series terms are
        # individually forced below q/128 before outward dyadic rounding.
        bounds = []
        for denominator in (5, 239):
            x, total, j = F(1, denominator), F(0), 0
            while True:
                total += (-1)**j*x**(2*j+1)/(2*j+1)
                j += 1
                next_term = (-1)**j*x**(2*j+1)/(2*j+1)
                if abs(next_term) <= self.quantum/128:
                    bounds.append((min(total,total+next_term), max(total,total+next_term)))
                    break
        a, b = bounds
        result = self.interval(16*a[0]-4*b[1],16*a[1]-4*b[0])
        assert result.width <= 3*self.quantum
        return result

    def trig_terms(self):
        n = 1
        while max(F(4**(2*n+1),factorial(2*n+1)),
                  F(4**(2*n+2),factorial(2*n+2))) > self.quantum:
            n += 1
        return n

    def sincos_turns(self, turns):
        """Enclose exact sin/cos(2*pi*turns); turns is an exact rational."""
        turns = rational(turns)
        turns -= (turns+F(1,2)).numerator // (turns+F(1,2)).denominator
        x = self.pi()*self.interval(2*turns)
        if max(abs(x.lower),abs(x.upper)) > 4:
            raise ArithmeticError("Range reduction did not reach [-4,4]")
        square = x*x
        st, ct = x, self.interval(1)
        sine, cosine = st, ct
        for j in range(1,self.trig_terms()+1):
            st = -st*square/((2*j)*(2*j+1))
            ct = -ct*square/((2*j-1)*(2*j))
            sine, cosine = sine+st, cosine+ct
        # Lagrange remainders are each <=q over the entire reduced interval.
        guard = self.interval(-self.quantum,self.quantum)
        return sine+guard, cosine+guard


@dataclass(frozen=True)
class Dyadic:
    context: DyadicContext
    lo: int
    hi: int

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError("Reversed dyadic interval")

    @property
    def lower(self): return F(self.lo,self.context.scale)
    @property
    def upper(self): return F(self.hi,self.context.scale)
    @property
    def width(self): return F(self.hi-self.lo,self.context.scale)
    @property
    def midpoint(self): return F(self.lo+self.hi,2*self.context.scale)

    def cast(self, value):
        if isinstance(value,Dyadic):
            if value.context.bits != self.context.bits:
                raise ValueError("Mixed dyadic precisions")
            return value
        return self.context.interval(value)

    def __add__(self,value):
        value=self.cast(value)
        return Dyadic(self.context,self.lo+value.lo,self.hi+value.hi)
    __radd__=__add__
    def __neg__(self): return Dyadic(self.context,-self.hi,-self.lo)
    def __sub__(self,value): return self+-self.cast(value)
    def __rsub__(self,value): return self.cast(value)+-self
    def __mul__(self,value):
        value=self.cast(value)
        products=(self.lo*value.lo,self.lo*value.hi,self.hi*value.lo,self.hi*value.hi)
        return Dyadic(self.context,min(products)//self.context.scale,
                      _ceil_div(max(products),self.context.scale))
    __rmul__=__mul__
    def reciprocal(self):
        if self.lo<=0<=self.hi:
            raise ZeroDivisionError("Dyadic denominator interval contains zero")
        scale2=self.context.scale**2
        return self.context.interval(F(scale2,self.hi*self.context.scale),
                                     F(scale2,self.lo*self.context.scale))
    def __truediv__(self,value): return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value): return self.cast(value)*self.reciprocal()
    def sqrt(self):
        if self.lo<0: raise ValueError("Negative square-root interval")
        low=isqrt(self.lo*self.context.scale)
        target=self.hi*self.context.scale
        high=isqrt(target)
        if high*high<target: high+=1
        return Dyadic(self.context,low,high)


class WidthContext:
    """Prove maximum width of each point-evaluation interval uniformly.

    A node stores a rigorous domain for its exact real value and a width w
    such that EVERY computed interval at an allowed point has width <=w.
    Because that interval contains the exact value, it lies in domain+[-w,w].
    Mean-value bounds on this enlarged domain propagate widths. Each rounded
    multiplication, reciprocal or sqrt adds at most 2*2^-bits to its width.
    Addition and subtraction of dyadic endpoints are exact integer sums.
    """
    def __init__(self,bits=160):
        self.execution=DyadicContext(bits)
        self.domain=DyadicContext(max(bits,80))
        self.quantum=self.execution.quantum
        self.operations={"add":0,"multiply":0,"reciprocal":0,"sqrt":0}
        self.margins={}

    def ceil(self,value):
        value=rational(value)
        return F(_ceil_div(value.numerator*self.execution.scale,value.denominator),self.execution.scale)

    def constant(self,value):
        exact=rational(value)
        return WidthNumber(self,self.domain.interval(exact),self.execution.interval(exact).width)

    def input(self,low,high,*,exact_dyadic=False,width=None):
        if width is None: width=0 if exact_dyadic else self.quantum
        return WidthNumber(self,self.domain.interval(low,high),self.ceil(width))

    def sincos(self):
        """Uniform width for sincos_turns over all exact rational turns."""
        pi=self.input(3,4,width=3*self.quantum)
        multiplier=self.input(-1,1,width=self.quantum)
        x=pi*multiplier
        square=x*x
        st,ct=x,self.constant(1)
        sine,cosine=st,ct
        for j in range(1,self.execution.trig_terms()+1):
            st=-st*square/((2*j)*(2*j+1))
            ct=-ct*square/((2*j-1)*(2*j))
            sine,cosine=sine+st,cosine+ct
        guard=2*self.quantum
        return (self.input(-1,1,width=sine.width+guard),
                self.input(-1,1,width=cosine.width+guard))


@dataclass(frozen=True)
class WidthNumber:
    context: WidthContext
    domain: Dyadic
    width: F

    def cast(self,value):
        return value if isinstance(value,WidthNumber) else self.context.constant(value)
    def __add__(self,value):
        value=self.cast(value);self.context.operations['add']+=1
        return WidthNumber(self.context,self.domain+value.domain,self.context.ceil(self.width+value.width))
    __radd__=__add__
    def __neg__(self): return WidthNumber(self.context,-self.domain,self.width)
    def __sub__(self,value): return self+-self.cast(value)
    def __rsub__(self,value): return self.cast(value)+-self
    def __mul__(self,value):
        value=self.cast(value);self.context.operations['multiply']+=1
        ma=max(abs(self.domain.lower),abs(self.domain.upper))+self.width
        mb=max(abs(value.domain.lower),abs(value.domain.upper))+value.width
        width=ma*value.width+mb*self.width+2*self.context.quantum
        return WidthNumber(self.context,self.domain*value.domain,self.context.ceil(width))
    __rmul__=__mul__
    def reciprocal(self):
        self.context.operations['reciprocal']+=1
        if self.domain.lo<=0<=self.domain.hi: raise ZeroDivisionError("Uniform domain includes zero")
        minimum=min(abs(self.domain.lower),abs(self.domain.upper))-self.width
        if minimum<=0: raise ZeroDivisionError("Point-evaluation width reaches zero")
        width=self.width/(minimum*minimum)+2*self.context.quantum
        return WidthNumber(self.context,self.domain.reciprocal(),self.context.ceil(width))
    def __truediv__(self,value): return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value): return self.cast(value)*self.reciprocal()
    def sqrt(self):
        self.context.operations['sqrt']+=1
        minimum=self.domain.lower-self.width
        if minimum<=0: raise ValueError("Uniform sqrt margin is not positive")
        root_lower=self.context.domain.interval(minimum).sqrt().lower
        width=self.width/(2*root_lower)+2*self.context.quantum
        return WidthNumber(self.context,self.domain.sqrt(),self.context.ceil(width))


def _positive(value,name):
    if isinstance(value,_FormalSeries):
        _positive(value.coefficients[0],name)
        return value
    if isinstance(value,WidthNumber):
        lower=value.domain.lower-value.width
        value.context.margins[name]=min(value.context.margins.get(name,lower),lower)
    else:
        lower=value.lower
    if lower<=0: raise ValueError("Uncertified positive branch: "+name)
    return value


def physical_axis_formula(shape,rotors,epsilon,axis):
    """Exact algebra shared by interval execution and uniform width proof."""
    air=shape[10+axis]
    position=shape[8+axis]+6*air/(1-air*air).sqrt()
    for i,length in enumerate((shape[7],shape[7],shape[6])):
        index=shape[3+i]
        sine=epsilon*shape[i]*rotors[i]
        cosine=(1-sine*sine).sqrt()
        vertical=(index*index-air*air).sqrt()
        tg=air/vertical
        q=air*cosine+vertical*sine
        R=(1-q*q).sqrt()
        T=_positive(vertical*cosine-air*sine,'internal_normal')
        outgoing=air+(index*index-1)*sine/(T+R)
        _positive(q*sine+R*cosine,'forward_exit_vertical')
        tout=outgoing/(1-outgoing*outgoing).sqrt()
        slope=sine/cosine
        denominator=_positive(1-slope*tg,'propagation_denominator')
        position=(position+3*tg)*(1-slope*tout)/denominator+length*tout
        air=outgoing
    return position


class _FormalSeries:
    """Finite formal Taylor algebra over Dyadic or WidthNumber coefficients."""
    def __init__(self,coefficients):
        self.coefficients=list(coefficients)
        self.degree=len(self.coefficients)-1
    def constant(self,value):
        example=self.coefficients[0]
        if isinstance(example,WidthNumber):
            convert=example.context.constant
        else:
            convert=example.context.interval
        v=value if isinstance(value,(Dyadic,WidthNumber)) else convert(value)
        return _FormalSeries([v]+[convert(0) for _ in range(self.degree)])
    def cast(self,value): return value if isinstance(value,_FormalSeries) else self.constant(value)
    def __add__(self,value):
        value=self.cast(value)
        return _FormalSeries([a+b for a,b in zip(self.coefficients,value.coefficients)])
    __radd__=__add__
    def __neg__(self): return _FormalSeries([-c for c in self.coefficients])
    def __sub__(self,value): return self+-self.cast(value)
    def __rsub__(self,value): return self.cast(value)+-self
    def __mul__(self,value):
        value=self.cast(value)
        return _FormalSeries([sum((self.coefficients[i]*value.coefficients[k-i] for i in range(k+1)),
                                  self.constant(0).coefficients[0]) for k in range(self.degree+1)])
    __rmul__=__mul__
    def reciprocal(self):
        c=[1/self.coefficients[0]]
        for k in range(1,self.degree+1):
            c.append(-sum((self.coefficients[i]*c[k-i] for i in range(1,k+1)),
                          self.constant(0).coefficients[0])/self.coefficients[0])
        return _FormalSeries(c)
    def __truediv__(self,value): return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value): return self.cast(value)*self.reciprocal()
    def sqrt(self):
        c=[self.coefficients[0].sqrt()]
        for k in range(1,self.degree+1):
            cross=sum((c[i]*c[k-i] for i in range(1,k)),self.constant(0).coefficients[0])
            c.append((self.coefficients[k]-cross)/(2*c[0]))
        return _FormalSeries(c)
    def evaluate(self,value):
        result=self.coefficients[-1]
        for c in reversed(self.coefficients[:-1]): result=result*value+c
        return result


def uniform_remainder_arithmetic_certificate(center,radii,epsilon,*,bits=192):
    """Width of F_epsilon minus its degree-four Taylor polynomial.

    Both terms use validated dyadic arithmetic; subtracting them adds their
    interval widths without any relative-cancellation assumption. This is a
    uniform arithmetic envelope, not an evaluation of a physical record.
    """
    epsilon=rational(epsilon);ctx=WidthContext(bits)
    sine,cosine=ctx.sincos()
    width=max(sine.width,cosine.width)
    rotors=[ctx.input(-1,1,width=width) for _ in range(3)]
    shape=[ctx.input(rational(c)-rational(r),rational(c)+rational(r),exact_dyadic=True)
           for c,r in zip(center,radii)]
    prototype=_FormalSeries([ctx.constant(0) for _ in range(5)])
    tau=_FormalSeries([ctx.constant(0),ctx.constant(1)]+[ctx.constant(0) for _ in range(3)])
    series_shape=[prototype.constant(p) for p in shape]
    series_rotors=[prototype.constant(u) for u in rotors]
    polynomial=[];forward=[]
    for axis in range(2):
        polynomial.append(physical_axis_formula(series_shape,series_rotors,tau,axis).evaluate(epsilon))
        forward.append(physical_axis_formula(shape,rotors,epsilon,axis))
    widths=[a.width+b.width for a,b in zip(forward,polynomial)]
    return dict(bits=bits,epsilon=epsilon,degree4_polynomial_widths=[p.width for p in polynomial],
                forward_widths=[f.width for f in forward],remainder_evaluation_widths=widths,
                maximum_remainder_evaluation_width=max(widths),
                exact_arithmetic_contract='integer dyadic intervals plus exact finite Taylor algebra',
                optical_record_evaluations=0)


def _normal_ratios(coefficients):
    l1,l2,l3,c003,c012,c021,c102,_=coefficients
    s=c003/(l3*l3*l3)
    return s,c012/(l2*l3*l3)/s,c021/(l2*l2*l3)/s,c102/(l1*l3*l3)


def _normal_quintic(n,u,v):
    contrast=n-1;k=n*n-n+1;den=u*k+2*contrast;fac=3*n+1
    return v*n*fac*fac*k-3*(n+1)*den*den+2*contrast*fac*den


def normal_readout_from_root(coefficients,n):
    """The explicit normal eight-hardware readout, over either interval type."""
    s,u,v,w=_normal_ratios(coefficients)
    c=n-1;k=n*n-n+1
    ratio2=c*(3*n+1)/(u*k+2*c)
    distance=(k/(2*c*c*s)).sqrt()
    gap=distance*(ratio2-1)-3/n
    ratio1=(3*n+1)/(2+k*w/(c*s))
    middle=3/(distance*(ratio1+1-2*ratio2)+3/n)
    levers=(ratio1*distance,ratio2*distance,distance)
    b=[l/lever for l,lever in zip(coefficients[:3],levers)]
    m1=distance+2*gap+3/(middle*middle*middle)+3/(n*n*n)
    k1=2*coefficients[7]/(coefficients[0]*b[0]*b[0])-m1/levers[0]
    first=(2*k1+1+(4*k1+1).sqrt())/(2*k1)
    glasses=(first,middle,n)
    return [bb/(ng-1) for bb,ng in zip(b,glasses)]+list(glasses)+[distance,gap]


def bisect_normal_quintic(coefficients,*,steps=64,bits=192):
    """Exact rational bisection, with an interval monotonicity check.

    The input coefficients are exact rationals. A strict negative derivative
    and opposite endpoint signs certify one root in the declared interval.
    The returned midpoint has error <= (1/500)*2^(-steps-1).
    """
    if len(coefficients)!=8 or not isinstance(steps,int) or steps<0:
        raise ValueError('Expected eight coefficients and nonnegative integer steps')
    coefficients=list(map(rational,coefficients))
    _,u,v,_=_normal_ratios(coefficients)
    lo,hi=F(1599,1000),F(1601,1000)
    ctx=DyadicContext(bits)
    n=_FormalSeries([ctx.interval(lo,hi),ctx.interval(1)])
    slope=_normal_quintic(n,u,v).coefficients[1]
    if slope.upper>=0 or _normal_quintic(lo,u,v)<=0 or _normal_quintic(hi,u,v)>=0:
        raise ValueError('The fixed normal-root interval is not certified')
    for _ in range(steps):
        midpoint=(lo+hi)/2;value=_normal_quintic(midpoint,u,v)
        if value==0:return midpoint,F(0)
        if value>0:lo=midpoint
        else:hi=midpoint
    return (lo+hi)/2,(hi-lo)/2


def preseed_arithmetic_certificate(coefficient_midpoints,coefficient_radii,root_interval,
                                    root_error_gains,*,bits=192,bisection_steps=64):
    """Uniform explicit-readout arithmetic plus finite exact bisection error.

    Input box and root-error derivative gains are separately certified facts
    from the preseed-entry proof. This routine recomputes all elementary
    arithmetic-width envelopes on that supplied box.
    """
    if not (len(coefficient_midpoints)==len(coefficient_radii)==len(root_error_gains)==8):
        raise ValueError('Expected eight coefficient/gain entries')
    ctx=WidthContext(bits)
    coefficients=[ctx.input(rational(c)-rational(r),rational(c)+rational(r))
                  for c,r in zip(coefficient_midpoints,coefficient_radii)]
    n=ctx.input(*root_interval)
    outputs=normal_readout_from_root(coefficients,n)
    root_error=F(1,500*2**(bisection_steps+1))
    errors=[value.width+abs(rational(gain))*root_error for value,gain in zip(outputs,root_error_gains)]
    return dict(bits=bits,bisection_steps=bisection_steps,root_midpoint_error_bound=root_error,
                elementary_readout_widths=[value.width for value in outputs],
                combined_hardware_error_bounds=errors,
                maximum_combined_hardware_error=max(errors),
                exact_rational_root_bisection=True,optical_record_evaluations=0,
                assumption='Supplied coefficient/root domains and root-error gains are certified by preseed-entry proof')


def evaluate_normal_preseed(coefficients,*,bits=192,bisection_steps=64):
    """Finite validated eight-coordinate readout, returned on the dyadic grid.

    Coefficients are normalized using the fixed declared class scale. This
    computes alpha rather than the physical wedge sine epsilon*alpha. Each
    endpoint choice is covered by the uniform readout width certificate.
    """
    root,root_error=bisect_normal_quintic(coefficients,steps=bisection_steps,bits=bits)
    ctx=DyadicContext(bits)
    outputs=normal_readout_from_root([ctx.interval(c) for c in coefficients],ctx.interval(root))
    return [value.lower for value in outputs],dict(root_midpoint=root,root_error_bound=root_error,
                                                  interval_widths=[v.width for v in outputs],bits=bits)


POLYNOMIAL_POWERS=tuple(p for p in product(range(5),repeat=3) if sum(p)<=4)
CUBIC_POWERS=((0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,0,0),(0,2,0),(0,0,2),
              (1,1,0),(1,0,1),(0,1,1),(3,0,0),(0,3,0),(0,0,3),
              (2,1,0),(2,0,1),(1,2,0),(0,2,1),(1,0,2),(0,1,2),(1,1,1))
_CHEB=((1,),(0,1),(-1,0,2),(0,-3,0,4),(1,0,-8,0,8))
TAYLOR_FROM_CHEB=tuple(tuple(
    _CHEB[p[0]][q[0]]*_CHEB[p[1]][q[1]]*_CHEB[p[2]][q[2]]
    if all(q[i]<len(_CHEB[p[i]]) for i in range(3)) else 0
    for p in POLYNOMIAL_POWERS) for q in CUBIC_POWERS)


def chebyshev_columns(rotors):
    # Clenshaw recurrence, with exact small integer coefficients.
    one=rotors[0]*0+1
    tables=[]
    for u in rotors:
        values=[one,u]
        for j in range(2,5): values.append(2*u*values[-1]-values[-2])
        tables.append(values)
    return [tables[0][p[0]]*tables[1][p[1]]*tables[2][p[2]] for p in POLYNOMIAL_POWERS]


def exact_least_squares(matrix,values):
    """Exact rational normal equations with exact nonzero pivot checks.

    For 35 columns the uniform singular-value proof establishes invertibility;
    this routine independently refuses a singular supplied matrix. Floating
    arithmetic is not used. All intermediate integers have finite bit lengths.
    """
    A=[[rational(x) for x in row] for row in matrix]
    b=[rational(x) for x in values]
    if not A or not A[0] or len(A)!=len(b) or any(len(row)!=len(A[0]) for row in A):
        raise ValueError("Invalid least-squares dimensions")
    m=len(A[0])
    H=[[sum((row[i]*row[j] for row in A),F(0)) for j in range(m)]
       +[sum((row[i]*value for row,value in zip(A,b)),F(0))] for i in range(m)]
    for k in range(m):
        pivot=next((i for i in range(k,m) if H[i][k]),None)
        if pivot is None: raise ValueError("Singular rational design")
        H[k],H[pivot]=H[pivot],H[k]
        p=H[k][k]
        H[k]=[x/p for x in H[k]]
        for i in range(k+1,m):
            factor=H[i][k]
            if factor: H[i]=[a-factor*z for a,z in zip(H[i],H[k])]
    answer=[F(0)]*m
    for i in range(m-1,-1,-1):
        answer[i]=H[i][-1]-sum((H[i][j]*answer[j] for j in range(i+1,m)),F(0))
    return answer


def physical_record_enclosure(shape,speeds,phases_turns,epsilon,*,bits=160):
    """Callable validated evaluator; not executed by arithmetic controls.

    All supplied scalar parameters denote exact rationals (binary floats mean
    their exact binary values). Model/rotor/input uncertainties need separate
    budgets. Output comprises 200 interval pairs, at exact times k/20.
    """
    context=DyadicContext(bits)
    if len(shape)!=12 or len(speeds)!=3 or len(phases_turns)!=3 or rational(epsilon)<=0:
        raise ValueError("Expected twelve shape coordinates, three rotors, positive scale")
    beta=[context.interval(v) for v in shape]
    speeds,phases_turns=list(map(rational,speeds)),list(map(rational,phases_turns))
    result=[]
    for k in range(200):
        trig=[context.sincos_turns(n*F(k,20)+p) for n,p in zip(speeds,phases_turns)]
        result.append(tuple(physical_axis_formula(beta,[sc[1-axis] for sc in trig],rational(epsilon),axis)
                            for axis in range(2)))
    return result


def design_enclosures(speeds,phases_turns,*,bits=160):
    """Two interval200x35 designs; evaluates trigonometry, not optical rays."""
    if len(speeds)!=3 or len(phases_turns)!=3:
        raise ValueError("Expected three exact rational speeds and phases")
    context=DyadicContext(bits)
    speeds,phases_turns=list(map(rational,speeds)),list(map(rational,phases_turns))
    output=[[],[]]
    for k in range(200):
        trig=[context.sincos_turns(n*F(k,20)+p) for n,p in zip(speeds,phases_turns)]
        for axis in range(2):
            output[axis].append(chebyshev_columns([sc[1-axis] for sc in trig]))
    return output


def projected_step_from_enclosures(shape,data,forward,designs,left_inverse,epsilon,*,bits=160):
    """Finite rational correction from already validated forward/design arrays.

    Designs are the two 200x35 interval Chebyshev matrices. Their midpoints
    and residual midpoints are fed to exact rational LS. C and epsilon powers
    are exact rational, then the result is rounded to a dyadic point. Uniform
    error is certified separately by uniform_arithmetic_certificate.
    """
    epsilon=rational(epsilon);context=DyadicContext(bits)
    if (epsilon<=0 or len(shape)!=12 or len(data)!=200 or len(forward)!=200
            or len(designs)!=2 or any(len(d)!=200 for d in designs)
            or len(left_inverse)!=12 or any(len(row)!=40 for row in left_inverse)):
        raise ValueError("Invalid projected-step dimensions or scale")
    if any(len(row)!=2 for row in data) or any(len(row)!=2 for row in forward):
        raise ValueError("Expected two-axis observation/residual entries")
    if any(len(row)!=35 for d in designs for row in d):
        raise ValueError("Expected thirty-five polynomial columns")
    if any(entry.context.bits!=bits for row in forward for entry in row):
        raise ValueError("Forward intervals use a different precision")
    if any(entry.context.bits!=bits for d in designs for row in d for entry in row):
        raise ValueError("Design intervals use a different precision")
    coefficients=[]
    for axis in range(2):
        matrix=[[entry.midpoint for entry in row] for row in designs[axis]]
        residual=[(context.interval(data[k][axis])-forward[k][axis]).midpoint for k in range(200)]
        cheb=exact_least_squares(matrix,residual)
        coefficients.extend(sum((F(v)*d for v,d in zip(row,cheb)),F(0))/epsilon**sum(power)
                            for row,power in zip(TAYLOR_FROM_CHEB,CUBIC_POWERS))
    result=[]
    for beta,row in zip(shape,left_inverse):
        value=rational(beta)+sum((rational(c)*d for c,d in zip(row,coefficients)),F(0))
        # Choose a dyadic endpoint. Its error is <=q; it remains exactly
        # representable at the declared precision on the following iteration.
        result.append(context.interval(value).lower)
    return result


def uniform_arithmetic_certificate(center,radii,left_inverse,epsilon,*,bits=160,
                                    speed_radius=F(1,2000),data_noise=F(1,10**12)):
    """Prove a uniform point-evaluation/update error without optical records.

    Iterates are exact dyadic points in the supplied box. Speeds and phases
    fed to the evaluator are exact rationals. Shape/rotor truth uncertainty,
    data noise and finite iteration are separate from this arithmetic bound.
    For projection: gamma=(1-522*r0)/3 bounds sigma_min of the unnormalized
    Chebyshev design divided by sqrt(200). Exact rational normal equations
    remove numerical solve error. The verified interval widths bound matrix
    and residual approximation; all remaining inequalities use Fractions.
    """
    epsilon,speed_radius,data_noise=map(rational,(epsilon,speed_radius,data_noise))
    if epsilon<=0 or speed_radius<0 or 522*speed_radius>=1 or data_noise<0:
        raise ValueError("Invalid scale, rotor radius, or data allowance")
    if len(center)!=12 or len(radii)!=12 or len(left_inverse)!=12 or any(len(row)!=40 for row in left_inverse):
        raise ValueError("Expected twelve shape coordinates and a 12x40 C")
    center,radii=list(map(rational,center)),list(map(rational,radii))
    if any(r<=0 for r in radii): raise ValueError("Strictly positive radii required")
    ctx=WidthContext(bits)
    sine,cosine=ctx.sincos()
    trig_width=max(sine.width,cosine.width)
    rotors=[ctx.input(-1,1,width=trig_width) for _ in range(3)]
    shape=[ctx.input(c-r,c+r,exact_dyadic=True) for c,r in zip(center,radii)]
    outputs=[physical_axis_formula(shape,rotors,epsilon,axis) for axis in range(2)]
    forward_width=max(v.width for v in outputs)
    position_bound=max(max(abs(v.domain.lower),abs(v.domain.upper)) for v in outputs)
    columns=chebyshev_columns(rotors)
    design_width=max(v.width for v in columns)
    delta_matrix=6*design_width  # sqrt(35)<6, independent of 200 rows.
    gamma=(1-522*speed_radius)/3  # sqrt(8)<3 for Chebyshev normalization.
    if delta_matrix>gamma/2:
        raise ValueError("Precision does not certify the midpoint design's rank")
    residual_error=forward_width+ctx.quantum  # input scalar enclosure + F width.
    residual_bound=2*position_bound+data_noise
    # Let A be the true normalized design, B its midpoint approximation.
    # (B'B)(dB-dA)=B'(delta_b-Delta*dA)+Delta'*(b-A*dA).
    # sigma_min(B)>=gamma/2 gives this exact finite perturbation inequality.
    cheb_error=2*residual_error/gamma+6*delta_matrix*residual_bound/(gamma*gamma)
    row_norms=[sum(abs(v) for v in row) for row in TAYLOR_FROM_CHEB]
    scaled=[F(row_norm)*cheb_error/epsilon**sum(power)
            for row_norm,power in zip(row_norms,CUBIC_POWERS)]*2
    update_errors=[sum((abs(rational(c))*e for c,e in zip(row,scaled)),F(0))+ctx.quantum
                   for row in left_inverse]
    weighted=max(e/r for e,r in zip(update_errors,radii))
    return dict(scope='Uniform arithmetic certificate; no optical record evaluated',bits=bits,
                epsilon=epsilon,speed_radius=speed_radius,quantum=ctx.quantum,
                trigonometric_terms=ctx.execution.trig_terms(),trigonometric_interval_width=trig_width,
                forward_interval_width=forward_width,design_interval_width=design_width,
                position_abs_bound=position_bound,residual_abs_bound=residual_bound,
                normalized_design_min_singular_lower=gamma,
                midpoint_design_perturbation_upper=delta_matrix,
                chebyshev_coefficient_arithmetic_error=cheb_error,
                shape_update_error_bounds=update_errors,weighted_update_error_bound=weighted,
                operations_in_uniform_envelope=ctx.operations,
                computed_branch_margin_lower=ctx.margins,
                exact_rational_linear_solve=True,optical_record_evaluations=0,
                finite_iteration_certified=False,blind_initializer_certified=False)
