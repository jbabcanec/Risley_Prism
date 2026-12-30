> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/L_full_prior_extension.md)

# L. A uniform extension for every native two-prism competitor

2026-09-29. Theorems and explicit bounds. All inequalities refer to the
native prior of BRIEF. No optical record is evaluated. The rational
endpoint inequalities are checked by L_native_monotonicity.py.

This note removes the whole-torus admissibility and monotonicity
restrictions on competitors. A candidate need only be physical at the
measured timestamps. Its response has a uniformly controlled extension
to the phase torus that agrees with every one of those measurements.
The extension is an auxiliary function, not a claim that a ray exists
beyond total internal reflection.

## 1. Native monotonicity

Use sine tilts s1,s2 in [-.31,.31], m=s/sqrt(1-s^2), and the one-axis
transfer notation of G2. The following strict rational envelopes hold:

    |m|<.327, cos(phi)>.95, |sin(beta)|<.423,
    |T|<.5, |tau1|<.35, |Q1|=|p+6T+3tau1|<9.05.

The first prism never reaches TIR. Its tangential outgoing sine q1 is
increasing in the incoming sine and tilt, with maximum at positive
endpoints and n1=1.8. At that endpoint B1<1.75, w<.951, whence

    |q1|<.423*.951+1.75*.31<.945, R1>.327.

The outgoing direction is increasing in incoming sine and tilt; at a
positive tilt it is increasing in n. Thus its maximum satisfies

    |a1|<.945*.951-.327*.31<.8,
    v1>.6, |t1|<4/3.

Let pj denote the lateral coordinate on exit face j. Direct propagation
then gives

    |p1|<=9.05/(1-.327*.35)<10.3,
    |P1|<=10.3+(15+.327*10.3)*4/3<35,
    |tau2|<.8, |Q2|=|P1+3tau2|<37.4,
    |p2|<=37.4/(1-.327*.8)<51,
    Hface2=B2 w2-a1 s2>1.02*.95-.8*.31>.7.          (L1)

Throughout the transmitted part of the second-prism tilt interval its
outgoing vertical component is greater than .1. Indeed the positive
critical face angle is

    phi_c=arcsin(1/n2)-arcsin(a1/n2)
          >=(1-|a1|)/n2>1/9.

At the positive critical endpoint the outgoing angle is pi/2-phi_c.
Direction monotonicity and reflection give v2>=sin(1/9)>.1.

**Lemma L1.** The ratio Rcal=T2'/ell2, with derivative in the incoming
tangent, is greater than 3/10 throughout the native transmitted domain.

Proof. Write a for the incoming sine, v0=sqrt(1-a^2), q=a w+B s,
R=sqrt(1-q^2), v=R w+q s. The exact ratio is

    Rcal=v0^3 (n^2-q^2)/[(n^2-a^2)(1-q^2)v]
         =v0^3 (w-a s/B)^2/[(1-q^2)v].             (L2)

Reflection permits a>=0. For a<=.6 the first expression is at least
v0^3>=.512: (n^2-q^2)/(1-q^2)>=n^2, n^2-a^2<=n^2, v<=1.
For .6<=a<=.8, q and the outgoing direction are positive for every
s in the tilt interval. The first expression increases with s, so its
minimum is at s=-.31. There the second expression decreases with n:
w+.31a/B decreases, while q decreases and both 1-q^2 and v increase.
Set n=1.8. In that expression the factor multiplying v0^3 increases
with a, whereas v0^3 decreases.

On [l,u] use v0(u)^3 times that increasing factor at l. The rational
square-root enclosure k/2^80<=sqrt(x)<(k+1)/2^80, where
k=floor(sqrt(floor(2^160 x))), proves respectively the lower bounds
.43,.38,.31 on [.6,.7],[.7,.75],[.75,.8]. These three inequalities are
checked with integer arithmetic by L_native_monotonicity.py. They are
endpoint bounds on intervals, not sampled tests. QED.

**Theorem L2.** The native P=2 position is strictly increasing in each
sine tilt wherever the ray is transmitted.

Proof. Use the exact lever recursion and criterion (T_i) in
IDENTIFIABILITY_THEORY_2026_09_18.md, Theorem T. Put x=m2 p2. Then

    E2=tau2'(3+x)+(d-x)Rcal, |x|<.327*51,
    0<tau2'<=10/13, Rcal>.3.

If x>=-3, E2>.3(50-.327*51)>9. If x<-3, its lower bound is
(10/13)(3+x)+.3(50-x), minimized at x=-.327*51, and is again >9.
The universal bound |tan(b) cos(c)|<.47 yields the two positive margins

    (2-.327*10.3+9)*.95-.47*10.3>2,
    (50-.327*51)*.95-.47*51>7.                      (L3)

These imply both inequalities (T_i). Possible negative glass path
lengths in the algebraic model have not been assumed away. QED.

## 2. Continuous saturation at the last TIR boundary

For fixed s1 put alpha=arcsin(a1/n2), c=arcsin(1/n2). Replace the last
face angle phi=arcsin(s2) by

    phi_* = max(-c-alpha, min(phi,c-alpha)).         (L4)

Evaluate the continuous second-prism transfer at phi_*, including its
critical limits. Call the result Htilde(s1,s2). The critical interval
contains zero, so |phi_*|<=|phi|; all bounds in (L1) remain valid.
At its two saturated boundaries the position is respectively

    d cot(c-alpha),  -d cot(c+alpha).                (L5)

Here ell=0 and the incoming position drops out. Both expressions
increase with alpha. On the interior use Theorem L2. This proves that
Htilde is continuous and nondecreasing in both variables on the full
tilt square. It equals the physical response at every transmitted
state, including its critical limit when that is admitted.

**Lemma L3.** Uniformly over all native hardware, on that square,

    |Htilde|<4000,
    |Htilde(s)-Htilde(s')|<=2000000 ||s-s'||_infinity^(1/2). (L6)

Proof. With the clipped last tilt the response is
Q2 B2 R2/(v2 Hface2)+d b2/v2. Its absolute value is less than
38*1.8/.07+200/.1<4000.

Here are explicit difference bounds, to fix the continuity constant.
Let h=||s-s'||_infinity<=.62. First-prism differentiation gives
|theta1_s|<7, |a1_s|<7, |t1_s|<20, |p1_s|<5, |P1_s|<400,
|Q2_s|<500 and |alpha_s|<7. For example

    |P1_s|<5+(15+.327*10.3)20+(1.17*10.3+.327*5)4/3<400.

Min and max preserve the largest of their argument difference bounds.
Thus |Delta phi_*|<=7h; also alpha+phi_* is alpha+phi clipped to
[-c,c], so its difference is <=9h. Consequently, writing w,s for the
clipped face values,

    |Delta s|,|Delta w|<=7h, |Delta q|<=17h,
    |Delta R|<=sqrt(34h)<6sqrt(h),
    |Delta B2|<=6h, |Delta Q2|<=500h,
    |Delta b|<=33sqrt(h), |Delta v|<=26sqrt(h),
    |Delta Hface|<=27sqrt(h).

The denominator v Hface is >=.07, has modulus <=2.1 and difference
<=82sqrt(h). The numerator Q2 B2 R has modulus <=68.4 and difference
<=1540sqrt(h). Quotient subtraction therefore bounds the response
difference by

    {200(33/.1+26/.01)+1540/.07+68.4*82/.0049}sqrt(h)
       <2000000 sqrt(h).

This proof uses |sqrt(x)-sqrt(y)|<=sqrt(|x-y|) for nonnegative x,y,
so it remains valid at TIR. QED.

Define the complex torus extension

    Z(gamma)=Htilde_x(A1 cos gamma1,A2 cos gamma2)
              +i Htilde_y(A1 sin gamma1,A2 sin gamma2).

In the geodesic maximum distance on the torus, (L6) gives

    ||Z||_infinity<=M=8000,
    |Z(gamma)-Z(gamma')|<=C_H sqrt(dist(gamma,gamma')),
    C_H=4000000.                                   (L7)

## 3. Uniform generator visibility and dominance

Put h0=10^(-6). G2's small-complex-tilt proof applies in the sine-tilt
bidisk |s_i|<=1/25, with |H|<400. Cauchy's inequality gives absolute
second partial derivatives <=2000000 on |s_i|<=1/50. G3's flat
gradient bounds give partial_s_i H>=12.5 at zero. Thus

    partial_s_i H>=8 when |s1|,|s2|<=h0.             (L8)

Only the flat-gradient inequalities of G3, not its computer-assisted
curvature inequality, are used for (L8).

**Lemma L4.** For the Fourier coefficients zeta_m of Z and either i,

    |zeta_ei|>=h0^2 |Ai|,
    |zeta_ei|-|zeta_m|>=h0^4 |Ai|/20
        if m_i!=0 and m!=e_i.                      (L9)

Moreover zeta_ei is real with sign Ai. If Ai=0, every coefficient
with m_i!=0 vanishes.

Proof. Apply Lemma D's integration by parts separately to x and the
cosine version of y. For a phase slice f(gamma_i)=Htilde(Ai cos
gamma_i,...), define the Stieltjes measure

    dnu_i=-sign(Ai) sin(gamma_i) d_i f.

It is nonnegative because the monotonic direction of f on each half
circle is the sign of -Ai sin(gamma_i). The slices are continuous
and of bounded variation. Integration by parts represents a cosine
coefficient using dnu_i and the kernel
sin(m_i gamma_i)/(m_i sin(gamma_i)), multiplied by the other cosine
factors. This kernel extends boundedly through sin(gamma_i)=0 and
has absolute value <=1. Thus Lemma D's inequalities hold for these
measures, without assuming differentiability at the TIR boundary.
On the small block |gamma_j-pi/2|<=h0 the measure has ordinary
density |Ai| partial_s_i H sin^2(gamma_i), with (L8)'s bound.

For a generator, integrate 8|Ai| sin^2(gamma_i) on that block for
each axis, dividing by (2pi)^2. The sum exceeds h0^2|Ai|. For
|m_i|>=2, the gap integrand sin^2(gamma_i)-
|sin(gamma_i)sin(m_i gamma_i)|/|m_i| is >.49 on the block,
which gives the stronger gap of order h0^2|Ai|.

For |m_i|=1 with another nonzero entry m_j, use

    integral_{-h0}^{h0} (1-|cos(m_j(pi/2+t))|)dt>=h0^3/8.

To check this inequality, if |m_j|h0<=pi/2 the least integral over
an interval of that length is centered at a maximum of |cos|.
The bound 1-|cos x|>=2 dist(x,pi Z)^2/pi^2 gives
4 m_j^2 h0^3/(3pi^2)>h0^3/8. If |m_j|h0>pi/2, complete periods
give the stronger bound h0(pi-2)/pi. The other block integral of
sin^2(gamma_i) exceeds h0. Adding the two axis densities gives
gap >=|Ai|h0^4/(2pi^2)>|Ai|h0^4/20.

Finally m=-e_i has gap twice the smaller positive first Fourier
coefficient of the two axes, which exceeds h0^2|Ai|. The polarization
identity makes zeta_ei real with sign Ai. QED.

**Lemma L5.** If m_j!=0, then

    |zeta_m|<=C_A |Aj|, C_A=20000000.                (L10)

Proof. If |Aj|>=.001, subtract the response with sj=0 before taking
the coefficient. Its complex oscillation is <=16000, proving the
claim with 16000000 in place of C_A. If |Aj|<=.001, all torus states
are physical. When j=2, |q2|<.81,R2>.58; when j=1,
|a1|<.43, |q2|<.96,R2>.28,|b2|<.83. In both cases v2>.5,Hface2>1.
The exact transfer derivatives then give

    |ell2|<4, |ell2_a|<250, |t2_a|<64,
    |ell2_s|<200, |t2_s|<40.

For clarity these follow from B>=1.02, |q_a|<1.25,
|R_a|<1.25/.28, |Hface_a|<1.11, and logarithmic differentiation
of ell=B R/(v Hface); for s use |q_s|<2.07 and |w_s|<.327.
The two position derivatives are bounded by

    500*4+7(38*250+200*64)<1000000,
    38*200+200*40<1000000.

Integration from sj=0 bounds complex oscillation by 2000000|Aj|.
This also proves the asserted coefficient bound. QED.

## 4. Uniform finite trigonometric approximations

For integer q>=1 use the tensor Fejer polynomial

    P_q Z=sum_{|m|_infinity<=q} w_m zeta_m exp(i m.gamma),
    w_m=(1-|m1|/(q+1))(1-|m2|/(q+1)),
    L_q=(2q+1)^2, tau(q)=40000000/sqrt(q+1).         (L11)

**Theorem L6.** Uniformly over every native competitor,

    ||Z-P_q Z||_infinity<=tau(q), |w_m zeta_m|<=M.

The filtered generators obey (L9) with both lower bounds divided
by two; (L10) remains valid without change.

Proof. The Fejer kernel with n=q+1 obeys
F(t)<=min(n,pi^2/(n t^2)). Splitting its normalized integral at pi/n
gives integral sqrt(|t|) F(t)dt/(2pi)<=5/sqrt(n).
The two-coordinate convolution and (L7) give 10 C_H/sqrt(n).
For m!=0, w_m<=w_ei=q/(q+1)>=1/2. If m_i!=0,
w_ei |zeta_ei|-w_m|zeta_m| is at least w_ei times the gap in (L9).
All other claims follow from positive convolution and w_m<=1. QED.

These bounds require no analytic extension of a candidate to its full
complex phase torus, no lower wedge bound and no speed assumption.
