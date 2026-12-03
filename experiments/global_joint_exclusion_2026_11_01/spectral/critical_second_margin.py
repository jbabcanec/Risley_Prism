"""A sharper native-prior second-exit margin from a bounded actual coordinate.

One-axis proof, with all18 original native parameters unknown. Reflect the
axis so the second prism's transmitted tangential sine q2 is positive. If
its UNIT exit root e2<=epsilon, q2>=sqrt(1-epsilon^2). Write face sine s,
cosine c, r=s/c, and internal normal R=sqrt(n2^2-q2^2). Then
 x1=c*q2-s*R, u2=c*q2-s*e2, t2=s*q2+c*e2,
 A2=e2*(1+r*q2/R)/(r*q2+e2), T2=(q2-r*e2)/(r*q2+e2).

The computed x1 lower exceeds the maximum first-prism outgoing sine for
nonpositive beam. That maximum is attained at beam0,n=n_max,s=sin18, by
the positive one-prism x/s derivatives and the sign(s) index derivative.
Thus beam>0. Also s2<0 would imply x1>=cos18*q_min>the established first
outgoing bound43/50, so s2>=0. Since x1>0, both initial and first outgoing
slopes are positive. With |source|<=5 and A1<=11/8, P1>=-55/8.

Consequently P2>=2*T2-(55/8)*A2. Combine its numerator BEFORE bounding:
 P2 >= [2*q_min-h*eps-r_max*eps*(2+h/R_min)]/(r_max+eps), h=55/8,
provided the displayed numerator is positive. No independent maximization
of T2 and A2, or assumption about a known beam, is made.

For the final prism, u2>=u_min implies glass slope g3>=g_min. If its face
is negative, g_min>tan18 implies T3-g3>0, hence A3>=1. The outgoing slope
increases with incoming sine and face sine and decreases with index on
this negative-face branch. Its minimum is enclosed at(u_min,n_max,-sin18).
The whole comparison rectangle is physical: D=c*B-s*x>0, q increases with
x and s and decreases with n, so q>=the positive endpoint value. Also
q<=x*c<c (x<1). Thus E>0 and c*E+s*q>0 since c^2>q^2. These inequalities
justify the comparisons without crossing a critical or backward branch.
Therefore
 Y>=P2_lower+3*g_min+50*T3_min.
For a nonnegative final face, T3>=T2>=u_min/(sin18+eps), and the positive
P2+3g3 term may be dropped: Y>=50*u_min/(sin18+eps).

Taking the smaller branch lower bound proves |Y|>=threshold. Thus any
actual compatible output with |Y|<threshold must have e2>epsilon. The
signed reflection only uses the symmetric native one-axis bounds; it does
not assume a physical prism-order symmetry or a second-axis equality.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourier_cell as fc
from risley_lattice.validated_arithmetic import DyadicContext


def theorem(epsilon=F(1,10),bits=128):
    eps=fc.q(epsilon)
    if not 0<eps<F(1,2):raise ValueError('Unit-root threshold must be in(0,1/2)')
    ctx=DyadicContext(bits);I=ctx.interval
    sn,cs=ctx.sincos_turns(F(1,20))  # exact native18 degrees
    smax,cmin=sn.upper,cs.lower
    rmax=(sn/cs).upper
    assert rmax<F(1,3)
    nmax=F(1801,1000)  # strict outer bound for the stored native glass upper
    assert F(1.8)<nmax and F(1.3)>=F(13,10)
    qmin=I(1-eps*eps).sqrt().lower
    normal_max=I(nmax*nmax-1+eps*eps).sqrt().upper
    normal_min=F(83,100)
    assert normal_min**2<F(13,10)**2-1
    x1_lower=cmin*qmin-smax*normal_max
    x1_if_second_face_negative=cmin*qmin

    # First-prism upper at a nonpositive beam: after monotone comparison,
    # a0=0, n=nmax, and s=smax. Evaluate this one algebraic endpoint exactly.
    s=I(smax);c=(1-s*s).sqrt();q=I(nmax)*s
    first_exit=(1-q*q).sqrt()
    first_out=q*c-first_exit*s
    first_out_upper=first_out.upper
    first_nonpositive_beam_guard=(x1_lower>first_out_upper)
    second_face_nonnegative_guard=(x1_if_second_face_negative>F(43,50))
    h=F(55,8)
    numerator=2*qmin-h*eps-rmax*eps*(2+h/normal_min)
    denominator=rmax+eps
    if not (first_nonpositive_beam_guard and second_face_nonnegative_guard and numerator>0):
        raise ValueError('Requested threshold lacks an established upstream sign/numerator guard')
    P2_lower=numerator/denominator
    u2_lower=cmin*qmin-smax*eps
    t2_upper=smax+eps
    assert 0<u2_lower<1 and t2_upper>0
    B3_upper=I(nmax*nmax-u2_lower*u2_lower).sqrt().upper
    g3_lower=u2_lower/B3_upper
    assert g3_lower>rmax and P2_lower+3*g3_lower>0

    # Last-prism negative-face endpoint. All quantities below are interval
    # enclosures of one exactly specified rational input triple, not samples.
    incoming=I(u2_lower);n=I(nmax);s=I(-smax)
    c=(1-s*s).sqrt();B=(n*n-incoming*incoming).sqrt()
    q=incoming*c+B*s
    assert q.lower>0 and q.upper<1
    R=(1-q*q).sqrt()
    outgoing=q*c-R*s;vertical=q*s+R*c
    assert outgoing.lower>0 and vertical.lower>0
    final_slope_lower=(outgoing/vertical).lower
    negative_face_lower=P2_lower+3*g3_lower+50*final_slope_lower
    nonnegative_face_lower=50*u2_lower/t2_upper
    threshold=min(negative_face_lower,nonnegative_face_lower)
    return dict(unit_second_exit_threshold=eps,bits=bits,
        sine18_upper=smax,cosine18_lower=cmin,tangent18_upper=rmax,
        glass_upper_outer=nmax,q2_lower=qmin,second_internal_normal_upper=normal_max,
        second_internal_normal_lower=normal_min,
        first_incoming_to_second_lower=x1_lower,
        first_outgoing_nonpositive_beam_upper=first_out_upper,
        beam_must_be_strictly_positive_after_reflection=first_nonpositive_beam_guard,
        first_outgoing_if_second_face_negative_lower=x1_if_second_face_negative,
        first_outgoing_prior_upper=F(43,50),
        second_face_must_be_nonnegative_after_reflection=second_face_nonnegative_guard,
        P1_lower=-h,P2_numerator_lower=numerator,P2_denominator_upper=denominator,
        P2_lower=P2_lower,u2_lower=u2_lower,t2_upper=t2_upper,
        last_glass_slope_lower=g3_lower,last_endpoint_tangential_sine=(q.lower,q.upper),
        last_endpoint_slope_lower=final_slope_lower,
        negative_last_face_output_lower=negative_face_lower,
        nonnegative_last_face_output_lower=nonnegative_face_lower,
        absolute_output_lower_if_unit_second_root_at_most_threshold=threshold,
        all_original_native_parameters_unknown=True,prism_order_retained=True,
        shared_geometry_retained=True,beam_sign_deduced_not_assumed=True,
        applies_to_independent_axis_model=True)


def source_hashes():
    paths=[Path(__file__),fc.ROOT/'risley_lattice/validated_arithmetic.py',
           fc.ROOT/'risley_lattice/optical_margin_sharpening_2026_09_27.py',
           fc.ROOT/'risley_lattice/fmodel.py',fc.ROOT/'risley_lattice/exact_prior.py',
           fc.ROOT/'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md']
    return {str(p.relative_to(fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def certify_record(record,*,axis=0,epsilon=F(1,10),bits=128):
    y,eta=fc.record_contract(record)
    if type(axis) is not int or axis not in (0,1):raise ValueError('Axis0 or1 required')
    proof=theorem(epsilon,bits)
    threshold=proof['absolute_output_lower_if_unit_second_root_at_most_threshold']
    radii=tuple(abs(row[axis])+eta for row in y)
    ports=tuple(k for k,r in enumerate(radii) if r<threshold)
    return dict(schema='native_second_exit_output_margin.v1',
        status='all_axis_ports_proved' if len(ports)==len(y) else 'partial_axis_ports_proved' if ports else 'unresolved',
        axis=axis,sample_count=len(y),pointwise_allowance=eta,qualified_samples=ports,
        unit_second_exit_lower=proof['unit_second_exit_threshold'],strict_root_lower=True,
        compatible_output_abs_uppers=radii,minimum_output_contradiction_gap=min(threshold-radii[k] for k in ports) if ports else None,
        theorem=proof,record_binding=fc.digest(dict(y=y,eta=eta)),source_hashes=source_hashes(),
        physical_existence_proved=False,global_recovery_proved=False,
        interpretation='Necessary unit-root margin at qualified actual-record ports; no native parameter fixed')


def verify(record,certificate):
    try:
        fresh=certify_record(record,axis=certificate['axis'],epsilon=certificate['unit_second_exit_lower'],
                             bits=certificate['theorem']['bits'])
        return fc.digest(fresh)==fc.digest(certificate)
    except (ValueError,KeyError,TypeError,ArithmeticError):return False
