> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27.md)

# An explicit complex strip for the original seven-degree response

September 27, 2026. This follow-up preserves frozen v1-v12. It uses only
free identities and exact arithmetic on uniform scalar envelopes. No optical
state, record, expression value, derivative box, forward call or contractor
is evaluated.

For every native hardware/source choice, with all three physical wedge
angles in [-7,7] degrees, the original per-axis torus response extends
holomorphically to

    |Im theta_j| < rho = 1/128, j=1,2,3,

and obeys |F_axis|<1000 there. Consequently the original complex signal
Z=F_X+i F_Y obeys |Z|<2000. These constants also hold on the closed strip;
all branch and denominator inequalities below have strict slack. The width
is in rotor-phase RADIANS. It is neither an initial-error radius nor an
extension of the physical seven-degree wedge range.

This supplies explicit constants for the analytic-to-finite-sum lemma in
FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md. With these constants its
third-order Fourier-tail majorant lies between 33 billion and 34 billion
position units. That is a limitation of this particular sufficient bound,
not a lower bound for an actual optical tail or an impossibility theorem
for low-order approximation.

## 1. Prior results and retained scope

TARGETED_FINITE_SCAN_READOUT_2026_09_22.md, Section 12, already proves
explicit full-hardware local holomorphy: |u_i|<=3/100 and |h|<203, with
effective face sines s_i=A_i u_i and full original wedge priors. Its Section
12a proves a real slab and existence of a common complex neighborhood by
compactness, without an explicit width. GLOBAL_HARDWARE_TAIL_2026_09_22.md
already gives quantitative physical Taylor tails on full hardware boxes
for small wedges, including |sin ax|<=1/80 and 1/40. Those are prior
physical analytic-tail results. The addition here is an explicit strip
around the COMPLETE seven-degree real torus, with all native beams,
glasses, geometry and sources retained. The earlier numerical Taylor
enclosure machinery is not executed or modified.

Write A_j=sin(ax_j), with physical degree conversion understood, and

    s_j=A_j cos(theta_j) for X,
    s_j=A_j sin(theta_j) for Y.

The canonical source has these effective face sines because its tilted
normal is (tan(ax) cos(theta),tan(ax) sin(theta),1), normalized by sec(ax).
On the stated physical branch cos(ax)>0. The two axes use their original
separate scalar traces; no rotationally symmetric replacement is made.
For a record, theta_j=ay_j*pi/180+2*pi*N_j*t. All native speeds and phases,
including collisions, remain allowed. Their values are not needed for the
torus theorem. The proof works for every continuous real time.

The hardware parameters remain real and arbitrary in their native boxes:
stored-binary glass endpoints 1.3 and 1.8, d in[50,200], common gap g
in[2,15], independent beam angles in[-25,25] degrees and source positions
in[-5,5]. Rational outer bounds are n in[13/10,29/16], |A_j|<1/8 and
|tan(beta)|<15/32. In particular the stored-binary upper glass endpoint is
not replaced by the inward exact decimal 9/5. Initial position is
P0=p+6 tan(beta), so |P0|<125/16. This is complex extension in rotor
coordinates only; no complex hardware or source domain is asserted.

## 2. Original formulas and the frozen real bounds

For each axis and prism use exactly

    c=sqrt(1-s^2), B=sqrt(n^2-a^2),
    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, v=q*s+R*c,
    M=B*R/(v*T), P_next=M*(P+3*a/B)+ell*b/v,       (1)

where ell=g,g,d. All real roots are positive, a is the incoming UNIT
direction sine, and b is the next incoming sine. P is the signed transverse
position. This is the original transfer, with no clipping, root repair,
artificial denominator floor or positive-leg assumption.

The frozen SEVEN_DEGREE_RESEARCH, GAIN_REFINEMENT and RESPONSE_ENVELOPES
notes give the following uniform real bounds. Denote S=1/8, C=99/100,
N=29/16 and U=11/8. At stages i=1,2,3 respectively, put

    incoming |a| < A_i = (7/16,7/12,3/4),
    B > B_i = (6/5,8/7,21/20),
    |q| < Q_i = (2/3,13/16,125/128),
    R > R_i = (11/15,9/16,1/5),
    v > V_i = (13/16,2/3,2/5).

Also c>C, B<N, R<=1, v<=1 and 0<M<U. The stronger saved outgoing
sine bounds 1099/1920 and 71/96 justify the first two V_i; the looser
incoming caps alone would not justify 13/16 at stage one. The real T
has bounds

    T > L_i = C*B_i-A_i*S > 0,       T<=n<N.        (2)

The upper bound follows from q^2+T^2=n^2. The final outgoing bound is
|b3|<29/32. All facts above are whole-domain theorems, not values of a
chosen ray.

## 3. A root perturbation lemma and a rational induction

If z0=r0^2>0 and |z-z0|<r0^2, then Re z>0. Its principal square root
w is holomorphic there, has Re w>0, and

    |w-r0|=|z-z0|/|w+r0| <= |z-z0|/r0.           (3)

Indeed |w+r0|>=r0. Thus a proved positive REAL root floor gives a
complex root-difference bound without evaluating any root.

For theta=x+iy, |sin(theta)-sin(x)| and |cos(theta)-cos(x)| are at
most e^|y|-1. For 0<=r<1, the exponential power series gives
e^r<=1/(1-r). Hence on the closed rho=1/128 strip,

    |s(theta)-s(x)| <= (1/8)*rho/(1-rho)=1/1016 < e=1/1000.

The c-radicand difference is at most (2S+e)e<C^2; (3) gives

    |c(theta)-c(x)| < f=13/50000,

because (2S+e)e/C<f. Each complex stage is compared with the real
stage at Re theta, keeping the same hardware/source throughout.

Suppose its incoming sine difference has bound x_i. Define the following
NONNEGATIVE RATIONAL ENVELOPES, not optical quantities:

    b_i = (2*A_i+x_i)*x_i/B_i,
    q_i = x_i*(1+f)+A_i*f+N*e+(S+e)*b_i,
    t_i = b_i*(1+f)+N*f+S*x_i+(A_i+x_i)*e,
    r_i = (2*Q_i+q_i)*q_i/R_i,
    y_i = q_i*(1+f)+Q_i*f+S*r_i+e*(1+r_i),
    z_i = Q_i*e+(S+e)*q_i+f+r_i*(1+f).           (4)

These bound respectively the differences in B,q,T,R,b,v. For the
B and R steps, application of (3) requires the explicitly checked tests

    (2*A_i+x_i)*x_i < B_i^2,
    (2*Q_i+q_i)*q_i < R_i^2.                     (5)

Use incoming caps x=(0,9/2500,1/100). Exact fraction arithmetic verifies

    y_i < (9/2500,1/100,1/30),
    z_i < (1/200,1/50,7/50),
    t_i < L_i,     z_i < V_i,                    (6)

together with (5). The first two y_i inequalities close the induction.
The initial incoming sine is unchanged since the real beam is fixed.
The control records every fraction and every strict slack, rather than
sampling complex phases or any optical parameter vector.

For completeness, define

    m_i = [N*r_i+b_i+b_i*r_i
            +U*(N*z_i+t_i+z_i*t_i)]
          /[(V_i-z_i)*(L_i-t_i)].                 (7)

This bounds the gain difference |M_complex-M_real|. It follows by
subtracting M0=B0*R0/(v0*T0) BEFORE taking absolute values:

    M-M0 = [(B*R-B0*R0)-M0*(v*T-v0*T0)]/(v*T).

The real inequalities B0,T0<N and R0,v0<=1 give (7). Exact arithmetic
gives m_i<(1/40,9/40,21/8), and consequently

    |M_i,complex| < (7/5,8/5,4).                 (8)

The stage-three gain inequality has positive rational slack and is checked
using the full fractions in (4), not rounded versions of the other caps.

## 4. Global branch selection and the output norm

Every radicand in (1) lies in the open right half-plane by (5) and the
c test. Every B, v and T denominator is nonzero by (3),(5),(6). Using
the principal square root therefore defines a SINGLE holomorphic function
on the full product strip, not just unrelated local square-root sheets.
Induction gives the same function as the positive original real trace on
the entire real torus. It is 2*pi-periodic in every phase. This also
explains why analytic continuation does not need an assumed branch
agreement with a clipped extension.

The same fractions give complex glass-root floors (6/5,9/8,1), complex
outgoing-vertical floors (4/5,16/25,13/50), and complex outgoing-sine
modulus caps (3/5,4/5,47/50). The last cap uses 29/32+1/30<47/50.
Thus the three complex air-slope caps are (3/4,5/4,47/13). Apply (1)
to absolute positions. The first stage obeys

    |P1| < (7/5)*(125/16+35/32)+15*(3/4) <24.

At stage two, 3*(7/12+9/2500)/(9/8)<8/5, so

    |P2| < (8/5)*(24+8/5)+15*(5/4) <60.

At stage three, incoming |a|<3/4+1/100=19/25 and |B|>1, so

    |P3| < 4*(60+57/25)+200*(47/13)
          =315964/325 <1000.                     (9)

All common-gap values and all source/distance endpoints are covered by
positive absolute majorants. No selected optical parameters or zero
source/beam simplification entered the argument. Applying (9) separately
to both axes gives |Z|<=|F_X|+|F_Y|<2000.

Equations (4)-(9) are also a reusable sufficient scalar certificate:
proved tighter REAL envelope data, smaller phase perturbations or tighter
geometry/source intervals may improve rho or the output norm. Such
improvements require rechecking every root/denominator inequality. This
note does not assert optimized constants or automatically valid bounds on
complex hardware perturbations.

## 5. What the explicit strip does and does not give

For Z, the existing contour-shift lemma now has certified constants
rho=1/128 and M=2000 on the complete native seven-degree torus. With
r=exp(-rho), its total-order-three tail majorant is

    T3(r)=2000*((1+r)^3/(1-r)^3-1
               -6*r-18*r^2-38*r^3).             (10)

The counts 6,18,38 are the exact nonzero shell counts 4j^2+2. This is
identical to the saved tail formula with K=3. Since its remaining
power-series coefficients are positive, T3 is increasing on(0,1).
The elementary bounds 127/128<r<128/129 imply, by exact rational
substitution into (10),

    33000000000 < T3(r) < 34000000000.             (11)

Equation (11) evaluates only the scalar MAJORANT, never an optical
coefficient, sample or tail. It supplies no lower bound on the actual
remainder. Even a separate trivial real-axis Fourier projection estimate
is much smaller than (11), so this is plainly a conservative certificate.
The new strip closes a missing hypothesis of the black-box transfer; it
does not establish a small harmonic remainder, separated sampled nodes,
nonzero amplitudes, a physical generator assignment, or blind full18
identifiability. Sharper coefficient structure, mode selection, direct
remainder identities or substantially sharper analytic bounds are still
needed for a useful low-order finite-record theorem.

The accompanying control is
`experiments/seven_degree_complex_strip_2026_09_27.py`; its report is
`experiments/results/universal_attack_2026_09_27/seven_degree_complex_strip.json`.
It binds the source notes and canonical source text by hash, but imports
and executes no optical API. All numerical optical execution counters are
zero.
