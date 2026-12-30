"""Prior-wide cross-axis Snell energy bounds with exact rational replay.

All eighteen native parameters remain unknown. The original 18-degree wedge,
25-degree beam and stored-binary glass priors are used, never a local box.
The first-stage orientation cover is one-dimensional and independent of data.
The second-stage bound exploits BOTH axes sharing one glass and one rotor norm.
"""
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from math import isqrt
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from risley_lattice.exterior_relaxation import tangent_bounds
from risley_lattice.exact_prior import ORIGINAL_GLASS_HI,ORIGINAL_GLASS_LO

BITS=80
SCALE=1<<BITS


def up(q):
    q=F(q);value=q*SCALE
    return F(-((-value.numerator)//value.denominator),SCALE)


def down(q):
    q=F(q);value=q*SCALE
    return F(value.numerator//value.denominator,SCALE)


def sqrt_bounds(q):
    q=F(q)
    if q<0:raise ValueError('Negative square root')
    numerator=q.numerator*SCALE*SCALE
    root=isqrt(numerator//q.denominator)
    lower=F(root,SCALE)
    upper=lower if root*root*q.denominator==numerator else F(root+1,SCALE)
    assert lower*lower<=q<=upper*upper
    return lower,upper


def sine_upper(angle_pi_fraction):
    _,t=tangent_bounds(F(angle_pi_fraction),bits=BITS)
    lower,_=sqrt_bounds(1+t*t)
    # t/sqrt(1+t²) increases on t>=0. Lowering the denominator is outward.
    return up(t/lower)


@lru_cache(maxsize=1)
def native_caps():
    x=sine_upper(F(25,180))
    beta=sine_upper(F(18,180))
    # Validate the whole first-stage rectangle, including the tiny cap padding.
    # q=x*c+B*s grows in x,s,n there. B*c-x*s>0 and x²+s²<1
    # also guarantee positive incoming normal and forward branch.
    assert x*x+beta*beta<1
    assert ORIGINAL_GLASS_LO**2*(1-beta*beta)>x*x
    b_upper=sqrt_bounds(ORIGINAL_GLASS_HI**2-x*x)[1]
    c_upper=sqrt_bounds(1-beta*beta)[1]
    q_upper=up(x*c_upper+beta*b_upper)
    assert q_upper<1
    return dict(incoming_axis_abs_upper=x,face_sine_radius_upper=beta,
        glass_upper=ORIGINAL_GLASS_HI,glass_lower=ORIGINAL_GLASS_LO,
        first_rectangle_tangential_upper=q_upper,
        first_rectangle_root_squared_lower=down(1-q_upper*q_upper),
        original_native_prior=True,local_box_used=False)


@lru_cache(maxsize=16384)
def first_outgoing_upper(face_sine_squared_upper):
    """Upper |u| for an unknown first prism on a capped face component.

    The positive first-stage rectangle is transmitted and forward throughout.
    The exact Snell derivatives u_x=t*T/(B*chi),
    u_s=t*(T-chi)/(c*chi), u_n=t*n*s/(B*chi) are nonnegative
    (T²-chi²=n²-1). Odd reflection covers either rotor/beam sign.
    Thus the positive x,s,n endpoint maximizes absolute outgoing direction.
    Only that endpoint is interval-evaluated here; no intermediate optical
    path in the actual scanner is assumed.
    """
    caps=native_caps();x=caps['incoming_axis_abs_upper'];n=caps['glass_upper']
    s2=F(face_sine_squared_upper)
    if not 0<=s2<=caps['face_sine_radius_upper']**2:
        raise ValueError('Face component leaves original-prior outer cap')
    s=sqrt_bounds(s2)[1]
    cl,cu=sqrt_bounds(1-s*s)
    bl,bu=sqrt_bounds(n*n-x*x)
    ql=down(x*cl+s*bl);qu=up(x*cu+s*bu)
    assert 0<=ql<=qu<1
    el,_=sqrt_bounds(1-qu*qu)
    upper=up(qu*cu-s*el)
    assert 0<upper<1
    return upper


def joint_tangent_energy_upper(incoming_squared_upper,face_squared_upper,glass_upper):
    """Sharp joint qx²+qy² cap from two Cauchy bounds sharing the same Z.

    Put A=x²+y², B=sx²+sy², Z=sx²*x²+sy²*y² and C=2*n²-A-n²*B.
    The cross term is bounded both by sqrt((n²B-Z)(A-Z)) and
    sqrt(Z(C+Z)). Including A+n²B-2Z, the first bound decreases in Z
    and the second increases; they intersect at Z=A*B/2. This gives
    A+n²B-A*B+2*sqrt(A*B*(n²-A/2)*(1-B/2)).

    It increases in A,B in this function's checked domain A<n²*(2-B),
    and in positive n. Bounds on A,B,n can therefore be substituted safely.
    """
    A,B,n=map(F,(incoming_squared_upper,face_squared_upper,glass_upper))
    if not (0<=A<=2 and 0<=B<1 and n>1 and A<n*n*(2-B)):
        raise ValueError('Unproved monotone domain for joint bound')
    radical=A*B*(n*n-A/2)*(1-B/2)
    return up(A+n*n*B-A*B+2*sqrt_bounds(radical)[1])


def derive(bins=4096):
    if type(bins) is not int or not 16<=bins<=65536:
        raise ValueError('Orientation cover needs 16..65536 cells')
    caps=native_caps();b2=caps['face_sine_radius_upper']**2
    bounds=[]
    for j in range(bins):
        lower=b2*F(j,bins);upper=b2*F(j+1,bins)
        # Actual sx² lies in this closed cell; sy²<=b2-sx²<=b2-lower.
        ux=first_outgoing_upper(upper)
        uy=first_outgoing_upper(b2-lower)
        bounds.append(up(ux*ux+uy*uy))
    maximum=max(bounds)
    # Short rational final predicates; outward in the only sound direction.
    first_sq=F((maximum*10**6).__ceil__(),10**6)
    assert first_sq<ORIGINAL_GLASS_LO**2*(2-b2)
    second_tangent=joint_tangent_energy_upper(first_sq,b2,ORIGINAL_GLASS_HI)
    gap=down(2-second_tangent)
    gamma=F((gap*10**8).__floor__(),10**8)
    if gamma<=0:raise ArithmeticError('The orientation cover is too coarse to prove a positive joint margin')
    encoded='\n'.join(str(q) for q in bounds).encode()
    return dict(format='joint-axis-energy-v1',model='independent_axis',
        all18_native_parameters_unknown=True,original_native_prior=True,
        exact_arithmetic=True,dyadic_bits=BITS,orientation_cover_cells=bins,
        caps=caps,orientation_cell_bounds=tuple(bounds),
        orientation_bounds_sha256=hashlib.sha256(encoded).hexdigest(),
        first_outgoing_joint_squared_upper=first_sq,
        second_tangent_joint_squared_upper=second_tangent,
        second_normalized_exit_root_squared_sum_lower=gamma,
        reduced_graph_inequality='E_2x^2 + E_2y^2 >= gamma*(1+a_2^2)',
        transmitted_endpoints_only=True,actual_time_interpolation_assumed=False,
        candidate_or_generating_parameters_used=False,full18_recovery=False)


def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def replay(certificate):
    try:return plain(derive(certificate['orientation_cover_cells']))==certificate
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
