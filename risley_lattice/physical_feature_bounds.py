"""Uniform physical linear-defect derivatives for direct-data feature maps.

These are all-rotor parameter-box calculations. They do not fit observations
or equate finite-grid features with flat Taylor coefficients.
"""
from fractions import Fraction as F

from .affine_validated_arithmetic import ArithmeticDual
from .global_hardware_tail import _axis_with_margins


class DualSeries:
    """Finite Taylor algebra with interval-AD coefficients."""
    def __init__(self,coefficients):
        self.coefficients=list(coefficients)
        self.degree=len(self.coefficients)-1
    def constant(self,value):
        zero=self.coefficients[0].cast(0)
        return DualSeries([self.coefficients[0].cast(value)]+[zero]*self.degree)
    def cast(self,value):
        if isinstance(value,DualSeries):
            if value.degree!=self.degree:raise ValueError('Mixed series degrees')
            return value
        return self.constant(value)
    def __add__(self,value):
        value=self.cast(value)
        return DualSeries([a+b for a,b in zip(self.coefficients,value.coefficients)])
    __radd__=__add__
    def __neg__(self):return DualSeries([-a for a in self.coefficients])
    def __sub__(self,value):return self+-self.cast(value)
    def __rsub__(self,value):return self.cast(value)+-self
    def __mul__(self,value):
        value=self.cast(value);zero=self.coefficients[0].cast(0)
        return DualSeries([sum((self.coefficients[i]*value.coefficients[k-i] for i in range(k+1)),zero)
                           for k in range(self.degree+1)])
    __rmul__=__mul__
    def reciprocal(self):
        out=[1/self.coefficients[0]];zero=self.coefficients[0].cast(0)
        for k in range(1,self.degree+1):
            out.append(-sum((self.coefficients[i]*out[k-i] for i in range(1,k+1)),zero)/self.coefficients[0])
        return DualSeries(out)
    def __truediv__(self,value):return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value):return self.cast(value)*self.reciprocal()
    def sqrt(self):
        out=[self.coefficients[0].sqrt()];zero=self.coefficients[0].cast(0)
        for k in range(1,self.degree+1):
            out.append((self.coefficients[k]-sum((out[i]*out[k-i] for i in range(1,k)),zero))/(2*out[0]))
        return DualSeries(out)


def uniform_linear_defect_derivatives(shape, *, differentiated_coordinates=(0,1,2,8,9),degree=1):
    """Enclose F-P_degree and its selected physical parameter derivatives.

    Differentiation commutes with the finite Taylor/integral remainder on
    the verified compact physical box. The returned derivative bounds are
    with respect to ACTUAL wedge sines, not a scaled alpha coordinate.
    """
    from .validated_arithmetic import Dyadic
    if len(shape)!=12 or degree<0:
        raise ValueError('Expected twelve intervals and nonnegative degree')
    indices=tuple(differentiated_coordinates)
    if len(set(indices))!=len(indices) or any(not 0<=i<12 for i in indices):
        raise ValueError('Invalid derivative coordinates')
    ctx=shape[0].context;K=len(indices)
    coerce=lambda value:value if isinstance(value,Dyadic) else ctx.interval(value)
    const=lambda value:ArithmeticDual.constant(value,K,coerce)
    beta=[ArithmeticDual.parameter(x,indices.index(i),K,coerce) if i in indices else const(x)
          for i,x in enumerate(shape)]
    order=degree+1
    p=DualSeries([const(0)]*(order+1))
    tau=DualSeries([const(ctx.interval(0,1)),const(1)]+[const(0)]*(order-1))
    s=[p.constant(x) for x in beta]
    rotors=[p.constant(ctx.interval(-1,1)) for _ in range(3)]
    margins={}
    outputs=[_axis_with_margins(s,rotors,tau,axis,margins).coefficients[order] for axis in range(2)]
    bound=lambda v:max(abs(v.lower),abs(v.upper))
    return dict(polynomial_degree=degree,
                value_remainder_upper=tuple(bound(v.v) for v in outputs),
                differentiated_coordinates=indices,
                derivative_remainder_upper=tuple(tuple(bound(d) for d in v.d) for v in outputs),
                minimum_physical_margin=min(margins.values()),
                physical_margins=margins,optical_record_evaluations=0)
