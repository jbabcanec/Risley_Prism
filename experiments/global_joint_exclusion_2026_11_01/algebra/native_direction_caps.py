"""All-time outgoing direction caps on the ORIGINAL independent-axis prior.

This is data independent. It bounds outgoing vertical components, not the
normal exit roots. In particular the second exit root may vanish.

Write x for the incoming unit horizontal ray, s=sin(phi), c=sqrt(1-s*s),
B=sqrt(n*n-x*x), q=c*x+s*B, D=c*B-s*x, E=sqrt(1-q*q),
u=c*q-s*E, v=s*q+c*E. The retained branch has D>0,E>=0,v>0.

First stage: certify the ENTIRE outward native rectangle physical before
using u_x=v*D/(B*E)>0, u_s=v*(D-E)/(c*E)>0, u_n=v*n*s/(B*E).
After maximizing x and s, the face is positive, so n is maximized too.
Reflection (x,s)->(-x,-s) proves the symmetric horizontal cap.

Second stage: |x|<4/5. For any n in the native prior the positive critical
face is phi_c(x,n)=asin(1/n)-asin(x/n), with
sin(phi_c)=(sqrt(n*n-x*x)-x*sqrt(n*n-1))/(n*n).
Its x derivative is negative. Its n derivative is
(x/sqrt(n*n-x*x)-1/sqrt(n*n-1))/n<0; for x>=0 this follows
by squaring from x*x<1, and for x<0 both terms have negative sign.
The critical face lies in (0,pi/2), since n*n>1+x*x throughout.

q increases with phi on D>0, so the transmitted faces form an interval
containing zero. The outgoing angle increases there with derivative
D/E-1>0 (D*D-E*E=n*n-1), up to pi/2-phi_c at E=0.
Reflection bounds the other endpoint. Thus v>=sin(phi_c(X,N)) for the
outward X=4/5,N=1801/1000. No physical branch or critical endpoint is lost.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.exact_prior import export_prior
from risley_lattice.validated_arithmetic import DyadicContext


def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def sources():
    paths=(Path(__file__),ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/fmodel.py',
        ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',ROOT/'paper/OPTICAL_SHARED_CUT_2026_09_27.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def derive(*,bits=128):
    if type(bits) is not int or not 64<=bits<=512:raise ValueError('64..512 exact dyadic bits required')
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    if prior[3:6]!=((-F(18),F(18)),)*3 or prior[14:16]!=((-F(25),F(25)),)*2:
        raise ValueError('Original native wedge/beam prior changed')
    if any(not F(13,10)<=lo<=hi<=F(1801,1000) for lo,hi in prior[9:12]):
        raise ValueError('Original native glass enclosure changed')
    ctx=DyadicContext(bits);I=ctx.interval
    X=ctx.sincos_turns(F(25,360))[0].upper
    S=ctx.sincos_turns(F(18,360))[0].upper
    C=(1-I(S*S)).sqrt();nlo,nhi=prior[9]
    Bmin=I(nlo*nlo-X*X).sqrt().lower
    Dmin=C.lower*Bmin-S*X
    if Dmin<=0:raise ValueError('First rectangle D positivity failed')
    B=I(nhi*nhi-X*X).sqrt()
    Q=I(X)*C+I(S)*B
    if not 0<Q.lower<=Q.upper<1:raise ValueError('First rectangle transmission failed')
    Emin=(1-I(Q.upper*Q.upper)).sqrt().lower
    Vmin=C.lower*Emin-S*Q.upper
    if Vmin<=0:raise ValueError('First whole rectangle forward branch failed')
    E=(1-Q*Q).sqrt()
    U=Q*C-I(S)*E
    if not 0<U.upper<F(4,5):raise ValueError('First outgoing cap failed')
    first=dict(incoming_abs=X,face_sine_abs=S,face_cosine_lower=C.lower,
        native_index_interval=prior[9],entry_root_lower=Bmin,normal_D_lower=Dmin,
        transmitted_sine_abs=Q.upper,normal_exit_root_lower=Emin,
        whole_rectangle_forward_lower=Vmin,endpoint_outgoing_interval=(U.lower,U.upper),
        strict_outgoing_abs_cap=F(4,5),outgoing_vertical_lower=F(3,5),
        exact_horizontal_gap=F(4,5)-U.upper,
        whole_comparison_rectangle_physical=True)
    X2=F(4,5);N=F(1801,1000);NL=prior[10][0]
    D2=C.lower*I(NL*NL-X2*X2).sqrt().lower-S*X2
    if D2<=0 or NL*NL<=1+X2*X2:raise ValueError('Second critical-angle branch hypotheses failed')
    critical=(I(N*N-X2*X2).sqrt()-I(X2)*I(N*N-1).sqrt())/I(N*N)
    if not F(1,8)<critical.lower<=critical.upper<1:raise ValueError('Second vertical margin failed')
    horizontal=(1-I(critical.lower*critical.lower)).sqrt().upper
    # A simple rational cap avoids an algebraic constant in native DAGs.
    rational_cap=F(124,125)
    if not horizontal<rational_cap<1:raise ValueError('Second rational horizontal cap failed')
    second=dict(incoming_abs=X2,index_lower=NL,index_upper=N,
        native_index_interval=prior[10],full_wedge_D_lower=D2,
        critical_angle_below_right_angle_gap=NL*NL-1-X2*X2,
        critical_face_sine_interval=(critical.lower,critical.upper),
        strict_outgoing_vertical_lower=F(1,8),
        exact_vertical_gap=critical.lower-F(1,8),
        derived_outgoing_horizontal_abs=horizontal,
        strict_outgoing_abs_cap=rational_cap,
        exact_horizontal_gap=rational_cap-horizontal,
        normal_exit_root_lower=F(0),critical_normal_exit_allowed=True,
        all_transmitted_face_signs_retained=True)
    return dict(format='native_independent_axis_direction_caps_v1',model='independent_axis',
        scope='both axes at every sample and every time; original native18 prior',bits=bits,
        original_prior=prior,source_hashes=sources(),first=first,second=second,
        signed_prefix_clip_caps=(None,F(4,5),rational_cap,None),
        clip_rule='C0=B0; C1=min(C0+f1,4/5); C2=min(C1+f2,124/125); C3=C2+f3',
        clip_semantics='replace an upper-bound expression; never impose an upper cap on the old loose Bj',
        data_evaluated=False,candidate_read=False,truth_read=False,
        all18_native_parameters_free=True,normal_second_exit_root_positive_claimed=False,
        global_recovery_proved=False)


def verify(certificate):
    try:return digest(derive(bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def clip_caps(certificate):
    if not verify(certificate):raise ValueError('Changed direction source/prior/certificate')
    return tuple(None if x is None else F(x) for x in certificate['signed_prefix_clip_caps'])
