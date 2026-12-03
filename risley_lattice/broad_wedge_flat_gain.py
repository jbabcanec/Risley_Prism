"""Exact geometry-affine gains normalized by the initial-beam angular gain.

Separate kernel: prior geometry/monotone kernels remain unchanged.

Only whole parameter/effective-state boxes are evaluated. The normalized
geometry coordinates are r=1/d, v=g/d and z=p/d. Every position and wedge
position derivative is affine in these three coordinates. Their native
polytope has eight vertices; a positive affine lever denominator retains
the vertex-extremum property for linear-fractional functions.
"""
from fractions import Fraction as F
from itertools import product

from .validated_arithmetic import DyadicContext
from .monotone_prism_bounds import monotone_prism_bounds


def flat_angular_ratio(ctx,n,initial_air,initial_vertical,air,air_difference,s,ray):
    """Own angular derivative divided by its actual flat-beam gain.

    Natural, product and additive-defect identities are intersected. The
    optional quotient identity is used only when its extra denominator is
    positive as an interval. Every defect is exactly zero when all current
    and upstream effective wedges are zero, even on a broad hardware box.
    """
    I=ctx.interval
    def square(value):
        lo,hi=value.lower,value.upper
        return I(0 if lo<=0<=hi else min(lo*lo,hi*hi),max(lo*lo,hi*hi))
    def intersection(*values):
        lo,hi=max(v.lower for v in values),min(v.upper for v in values)
        if lo>hi:
            raise ValueError('Inconsistent exact flat-gain identities')
        return I(lo,hi)
    B,c,q,T,R=(ray[key] for key in ('B','c','q','T','R'))
    V0=initial_vertical
    B0=(n*n-square(initial_air)).sqrt()
    sine2=square(s)
    e=intersection(air_difference-air*sine2/(1+c)+B*s,q-initial_air)
    squared_difference=e*(q+initial_air)
    db_q=squared_difference/(B0+T)
    db_incoming=(air_difference*(air+initial_air)/(B0+B)
                 +B*sine2/(1+c)+air*s)
    db=intersection(db_q,db_incoming)
    dr=squared_difference/(V0+R)
    natural=V0*(B0+V0)*ray['inverse_TR']/(c*R)
    stable_product=(1+(db+dr)/(T+R))*(1+dr/R)*(1+sine2/(c*(1+c)))
    defect=(db*V0+squared_difference*(1+T/(V0+R))
            +R*(T+R)*sine2/(1+c))
    additive=1+defect/((T+R)*c*R)
    candidates=[natural,stable_product,additive]
    K=squared_difference*(1/(B0+T)+1/(V0+R))/(B0+V0)
    denominator=1-K
    quotient_used=denominator.lower>0
    if quotient_used:
        candidates.append((1+dr/R)/(c*denominator))
    ratio=intersection(*candidates)
    if ratio.lower<=0:
        raise ValueError('Unresolved positive flat angular ratio')
    return dict(ratio=ratio,exact_flat_defect=e,quotient_used=quotient_used,
                incoming_and_exit_glass_defects_intersected=True)


def physical_flat_gain_interval(ctx,n,initial_air):
    """K=sqrt((n^2-a0^2)/(1-a0^2))-1, monotone in n and |a0|."""
    I=ctx.interval
    alo,ahi=initial_air.lower,initial_air.upper
    abslo=F(0) if alo<=0<=ahi else min(abs(alo),abs(ahi))
    abshi=max(abs(alo),abs(ahi))
    def corner(ni,ai):
        n0,a0=I(ni),I(ai)
        V0=(1-a0*a0).sqrt()
        B0=(n0*n0-a0*a0).sqrt()
        return (n0*n0-1)/((B0+V0)*V0)
    lo,hi=corner(n.lower,abslo),corner(n.upper,abshi)
    return I(lo.lower,hi.upper)


def flat_gain_wedge_box(glass_intervals, distance_interval, gap_interval,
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
    flat_gain_intervals=tuple(physical_flat_gain_interval(ctx,n,original_air) for n in glasses)
    own_ratios=[]
    quotient_intersections=[]
    for index,(n,length) in enumerate(zip(glasses,(v,v,one))):
        label=str(index+1)+'/'
        s=interval(wedge_pairs[index])
        ray=monotone_prism_bounds(ctx,n,air,s,label=label)
        margins.update(ray['physical_margins'])
        c,Vin,B,q,T,R,Delta,outgoing,V=(ray[key] for key in
            ('c','Vin','B','q','T','R','Delta','outgoing','V'))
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
        # Divide the born derivative column by K_i=(B_i0/V0)-1.
        # Its stable interval is exactly one at the fully flat state.
        ratio=flat_angular_ratio(ctx,n,original_air,original_vertical,
            air,air_difference,s,ray)
        angle_wedge_derivative=ratio['ratio']
        own_ratios.append((angle_wedge_derivative.lower,angle_wedge_derivative.upper))
        quotient_intersections.append(ratio['quotient_used'])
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
        wedge_column_divisor='K_i*(1+(3-i)*g/d)' if lever_gain_normalized else 'K_i',
        physical_flat_angular_gain_intervals=tuple((v.lower,v.upper) for v in flat_gain_intervals),
        flat_angular_gain_definition='K_i=(n_i^2-1)/((B_i0+V0)*V0)',
        initial_beam_gain_must_be_retained_in_cross_axis_readout=True,
        own_flat_normalized_angular_ratio_intervals=tuple(own_ratios),
        optional_quotient_identity_used=tuple(quotient_intersections),
        physical_glass_and_lever_must_be_retained_in_readout=True,
        gain_is_divided_by_distance=True,
        gain_is_divided_by_own_glass_squared_minus_one=False,
        gain_is_divided_by_initial_beam_angular_gain=True,
        angle_source_coordinate='p/d',source_interval=(p0,p1),
        physical_margins=margins,minimum_physical_margin=min(margins.values()),
        effective_wedge_intervals=wedge_pairs,effective_wedge_sine_upper=amax,
        exact_geometry_vertex_extremum_used=True,
        monotone_prism_endpoint_enclosures_used=True,
        optical_record_evaluations=0,bits=bits)
