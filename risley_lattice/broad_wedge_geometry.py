"""Exact geometry-affine angle gains, with physical lever preconditioning.

Only whole parameter/effective-state boxes are evaluated. The normalized
geometry coordinates are r=1/d, v=g/d and z=p/d. Every position and wedge
position derivative is affine in these three coordinates. Their native
polytope has eight vertices; a positive affine lever denominator retains
the vertex-extremum property for linear-fractional functions.
"""
from fractions import Fraction as F
from itertools import product

from .validated_arithmetic import DyadicContext


def geometry_wedge_gain_box(glass_intervals, distance_interval, gap_interval,
        beam_sine_interval, wedge_sine_upper, source_interval=(-5, 5), *,
        bits=96, effective_wedge_intervals=None, lever_gain_normalized=True):
    if len(glass_intervals)!=3:
        raise ValueError('Three glass intervals required')
    ctx=DyadicContext(bits)
    I=ctx.interval
    def interval(pair):
        lo,hi=map(F,pair)
        if lo>hi:
            raise ValueError('Unordered interval')
        return I(lo,hi)
    glasses=tuple(interval(pair) for pair in glass_intervals)
    d0,d1=map(F,distance_interval)
    g0,g1=map(F,gap_interval)
    p0,p1=map(F,source_interval)
    if (not 0<d0<=d1 or not 0<=g0<=g1 or p0>p1
            or min(n.lower for n in glasses)<=1):
        raise ValueError('Invalid hardware box')
    amax=F(wedge_sine_upper)
    if not 0<=amax<1:
        raise ValueError('Invalid wedge sine bound')
    if effective_wedge_intervals is None:
        wedge_pairs=((-amax,amax),)*3
    else:
        wedge_pairs=tuple(tuple(map(F,pair)) for pair in effective_wedge_intervals)
        if len(wedge_pairs)!=3 or any(not -amax<=lo<=hi<=amax for lo,hi in wedge_pairs):
            raise ValueError('Invalid effective state subbox')
    vertices=tuple((F(1),1/d,g/d,p/d)
        for d,g,p in product((d0,d1),(g0,g1),(p0,p1)))
    class Affine:
        __slots__=('coefficients',)
        def __init__(self,coefficients):
            self.coefficients=tuple(coefficients)
        def __add__(self,other):
            if isinstance(other,Affine):
                return Affine(tuple(a+b for a,b in zip(self.coefficients,other.coefficients)))
            return Affine((self.coefficients[0]+other,)+self.coefficients[1:])
        __radd__=__add__
        def __neg__(self):
            return Affine(tuple(-c for c in self.coefficients))
        def __sub__(self,other):
            return self+-other
        def __mul__(self,other):
            if isinstance(other,Affine):
                raise ValueError('Position recursion must stay affine in geometry')
            return Affine(tuple(c*other for c in self.coefficients))
        def __truediv__(self,other):
            return Affine(tuple(c/other for c in self.coefficients))
        def hull(self,lever=0):
            values=[]
            for vertex in vertices:
                value=I(0)
                for coefficient,coordinate in zip(self.coefficients,vertex):
                    value+=coefficient*coordinate
                if lever:
                    value/=1+lever*vertex[2]
                values.append(value)
            return I(min(v.lower for v in values),max(v.upper for v in values))
    zero=Affine((I(0),)*4)
    r=Affine((I(0),I(1),I(0),I(0)))
    v=Affine((I(0),I(0),I(1),I(0)))
    z=Affine((I(0),I(0),I(0),I(1)))
    one=Affine((I(1),I(0),I(0),I(0)))
    margins={}
    def positive(value,name):
        margins[name]=value.lower
        if value.lower<=0:
            raise ValueError('Unresolved physical margin: '+name)
        return value
    def square(value):
        lo,hi=value.lower,value.upper
        return I(0 if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
    air=interval(beam_sine_interval)
    original_air=air
    original_vertical=positive(1-square(air),'incoming_vertical_squared').sqrt()
    air_difference=I(0)
    thickness=r*3
    flat_position=r*(6*air/original_vertical)
    centered_position=z
    angles=[I(0)]*3
    positions=[zero]*3
    source_gain=I(1)
    for index,(n,length) in enumerate(zip(glasses,(v,v,one))):
        label=str(index+1)+'/'
        s=interval(wedge_pairs[index])
        c=positive(1-square(s),label+'face_cosine_squared').sqrt()
        Vin=positive(1-square(air),label+'incoming_vertical_squared').sqrt()
        B=positive(n*n-square(air),label+'glass_vertical_squared').sqrt()
        q=air*c+B*s
        T=positive(B*c-air*s,label+'internal_normal')
        R=positive(1-square(q),label+'exit_TIR_margin').sqrt()
        Delta=(n*n-1)/(T+R)
        outgoing=air+s*Delta
        V=positive(1-square(outgoing),label+'outgoing_vertical_squared').sqrt()
        positive(q*s+R*c,label+'forward_exit_vertical')
        positive(T/(B*c),label+'propagation_denominator')
        M_minus_one=-s*q*Delta/(V*T)
        M=positive(1+M_minus_one,label+'source_multiplier')
        B0=positive(n*n-square(original_air),label+'flat_glass_vertical_squared').sqrt()
        flat_Q=flat_position+thickness*(original_air/B0)
        glass_difference=air_difference*(1/B+original_air*(air+original_air)/(B*B0*(B+B0)))
        Q=flat_Q+centered_position+thickness*glass_difference
        centered_exit=(centered_position*M+flat_Q*M_minus_one
            +thickness*(M*glass_difference))
        Ma=-s*Delta/(B*V*T)*(T+q*q/R+q*outgoing*T/(R*V)+q*q/T)
        Ua=1+s*q*Delta/(B*R)
        vertical_ratio=1+s*Delta*(outgoing+air)/(V*(Vin+V))
        contact=B/T*(s+q*R*V/T)
        angle_transfer=Ua*vertical_ratio
        # Own (n_i^2-1) is canceled before the derivative column is born.
        angle_wedge_derivative=1/((T+R)*c*R)
        V2=square(V)
        small_air=(thickness*(M*n*n/(B*B*B))+Q*Ma)*Vin
        next_angles,next_positions,numerators=[],[],[]
        for which in range(3):
            own=I(1 if which==index else 0)
            angle_next=angle_transfer*angles[which]+own*angle_wedge_derivative
            exit_small=positions[which]*M+small_air*angles[which]
            contact_term=Q*(own*contact*angle_wedge_derivative)
            next_angles.append(angle_next)
            next_positions.append(exit_small+(length*angle_next-contact_term)/V2)
            numerators.append(exit_small*V2+angle_next-contact_term)
        angles,positions=next_angles,next_positions
        source_gain*=M
        outgoing_difference=air_difference+s*Delta
        tangent_difference=outgoing_difference*(1/V+original_air*(
            outgoing+original_air)/(V*original_vertical*(V+original_vertical)))
        centered_position=centered_exit+length*tangent_difference
        flat_position=flat_Q+length*(original_air/original_vertical)
        air_difference=outgoing_difference
        air=outgoing
    E=centered_exit.hull()
    denominator=positive(1+2*outgoing*V*E+V2*square(E),'angle_flattening_denominator')
    gains=tuple(numerator.hull(2-i if lever_gain_normalized else 0)/denominator
                for i,numerator in enumerate(numerators))
    source=V2*source_gain/denominator
    return dict(
        angle_flattened_wedge_gain_intervals=tuple((g.lower,g.upper) for g in gains),
        angle_flattened_source_gain_interval=(source.lower,source.upper),
        angle_flattening_denominator_interval=(denominator.lower,denominator.upper),
        geometry_affine_coordinates=('1','1/d','g/d','p/d'),
        geometry_polytope_vertices=vertices,
        positive_affine_lever_normalization=bool(lever_gain_normalized),
        wedge_column_divisor='(n_i^2-1)*(1+(3-i)*g/d)' if lever_gain_normalized else '(n_i^2-1)',
        physical_glass_and_lever_must_be_retained_in_readout=True,
        gain_is_divided_by_distance=True,
        gain_is_divided_by_own_glass_squared_minus_one=True,
        angle_source_coordinate='p/d',source_interval=(p0,p1),
        physical_margins=margins,minimum_physical_margin=min(margins.values()),
        effective_wedge_intervals=wedge_pairs,effective_wedge_sine_upper=amax,
        exact_geometry_vertex_extremum_used=True,
        optical_record_evaluations=0,bits=bits)
