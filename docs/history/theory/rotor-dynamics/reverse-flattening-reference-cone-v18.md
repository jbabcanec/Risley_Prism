> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md)

# Reverse flattening, one common baseline, and sharper terminal gains

September 27, 2026. This is new v18 work. Frozen v1-v17 files are unchanged.
The controls contain only free symbolic identities, exact whole-domain
scalar envelopes and explicitly unrelated generic polynomials. There are
zero numerical optical or physical-rotor evaluations and no instantiated
optical observations.

For any one original axis/time row whose three normalized exit-root squares
are at least 1/2, and whose physical wedges are within fifteen degrees,
we prove the exact representation

    F-B0 = sum_(j=1)^3 gamma_j A_j u_j,
    d/3125 <= gamma_j <= d*(11/2,11/2,6)_j.             (1)

Here A_j=sin(ax_j), u_j is the corresponding signed sine/cosine rotor
factor, and B0 is one common all-flat baseline for that axis. Every native
glass, speed, phase, beam, source, gap and distance range is retained. They
are unknown arguments, not supplied hardware. The gains can differ by
axis, row and prism; their interval extremes need not be jointly realizable.

The half-margin can be proved directly, by the v16 original-output gate,
or by a complete v17 actual-order-hull witness. This result requires no
margin on the entire rotor torus, on unselected rows, or along an arbitrary
straight segment between two mixed-sign candidates. It supplies necessary
reference constraints, not joint injectivity, physical existence or full18
reconstruction.

## 1. Prior work and exact notation

The v10/v11 response notes already prove cancellation-preserving backward
response formulas and seven-degree finite-lag cones. The v15 note proves
positive fifteen-degree responses on the half-margin class; v16 makes that
margin sufficient from original output magnitudes; v17 proves actual
order-hull inheritance and an automatic terminal-flat reference band. The
September 17/18 observation separators and gain-times-tilt arguments are
earlier finite-lag predecessors. We do not claim a new generic support
algorithm or an arbitrary-pair fifteen-degree path theorem.

The new ingredient is a safe *ordered sequence of flattenings*, together
with sharper response bounds when all later faces are already flat. It
replaces a varying terminal reference by one common full flat baseline.

Use the original one-axis notation for each prism:

    a = incoming air sine, s = effective face sine, c=sqrt(1-s^2),
    B=sqrt(n^2-a^2), q=a*c+B*s, T=B*c-a*s,
    R=sqrt(1-q^2), b=q*c-R*s, v=q*s+R*c,
    Delta=T-R, M=B*R/(v*T), Q=P+3a/B,
    P_next=M*Q+ell*b/v,             ell=(g,g,d).

The native stored-binary index interval is enclosed outward by
13/10<=n<1801/1000<29/16. No decimal endpoint is imposed in its place.
The physical fifteen-degree face bound implies |s|<13/50 and c>24/25.
On the half-margin class, the frozen v15 proof gives

    |a|,|b|<1/sqrt(2), R^2>=1/2, v^2>1/2,
    B,T>109/100, R>7/10, |b/v|<1,
    |C|<13/16, C=-M_s*v^3/f_s,
    f_s=b_s=v*Delta/(c*R)>0, F_sj/d>1/3125.             (2)

The last inequality is the full output response, including every
downstream prism and the signed native source. It follows from the v15
source-gain and response-ratio floors. None of these are paraxial formulas.

## 2. Pointwise half-margin inheritance under 3 -> 2 -> 1

Start at the qualifying original row. Flatten prism 3 continuously from its
current s_3 to zero, then prism 2, then prism 1. During stage j all earlier
prisms stay fixed and all later faces are already zero.

The incoming a at stage j is fixed and has |a|<1/sqrt(2). Before imposing
transmission, the native face rectangle has

    T > (4/5)*(24/25)-13/50 =127/250>0,
    partial_s q=T/c>0.

The two endpoint q values are the current admissible q and a. Therefore
the whole interval has q^2<=1/2 and a positive R. Forward positivity follows
before using outgoing derivatives: for q*s>=0 it is direct; for q*s<0,
q=a*c+B*s is strictly between a*c and zero, so |q|<c and
(R*c)^2-(q*s)^2=c^2-q^2>0. Thus v>0.

Now b_s>0 orders the outgoing b between the current outgoing b and a.
Both are strictly inside the half-margin interval. Each later flat prism
has q=b, R=v=sqrt(1-b^2), M=1 and unchanged outgoing direction. Its
half-margin is inherited. All earlier directions are unchanged. This
proves the entire stage is safe and closes the induction in reverse order.

The proof is per qualified axis/time row. If several rows or both axes
qualify, the same amplitude-flattening sequence works at each of them.
It does not assert transmission at any unqualified row or at every rotor
phase. A zero face is allowed and needs no division.

Let F^(j) denote the row with prisms 1 through j at their original faces
and all later faces flat. For a possibly signed s_j,

    F^(j)-F^(j-1)
      = s_j * integral_0^1 partial_sj F(s_1,...,s_(j-1),t*s_j,0,...,0) dt.

The integral defines gamma_j even when s_j=0. Summing telescopes to (1).
This staircase integral uses neither convexity of the full feasible domain
nor a common straight segment between arbitrary candidates.

## 3. Upper responses with later faces flat

First sharpen an elementary half-margin envelope. Since
T^2=R^2+n^2-1,

    (R+1)^2-T^2=2R+1-(n^2-1)
                 >12/5-585/256=147/1280>0,

we have Delta<1. This includes both wedge signs and all native indices.
Using |q|/R<=1 gives

    f_s/v^3 = Delta/(c*R*v^2) <125/42,
    f_s = Delta*(1+q*s/(c*R)) <61/48.                  (3)

Every later flat glass plate has incoming sine b and root
B_r(b)=sqrt(n_r^2-b^2). Its angular derivative satisfies

    J_r=3n_r^2/B_r^3 = (3/B_r)*(1+b^2/B_r^2)
          <(300/109)*(1+50/119)=50700/12971<4.           (4)

This preserves n_r^2=B_r^2+b^2 before taking bounds, rather than combining
an unrelated maximal index numerator with a minimal root denominator.

With later faces flat, exact forward composition simplifies to

    F = M_j Q_j + [d+(3-j)g]*b/v
                       + 3b*sum_(r>j) 1/B_r(b).

Differentiation, using Q_j independent of its current face and the exact
contact identity in (2), yields

    F_sj = f_sj*{[d+(3-j)g-Q_j*C_j]/v_j^3
                                      +sum_(r>j) J_r}. (5)

This keeps the effects of the shared gap and all later glass plates.
Applying a general three-prism bound before flattening would discard the
identities M_r=1 and partial_a M_r=0 for those later flat faces.

The v15 source/position bounds remain valid throughout the staircase:

    q1=285/32,
    q2(g)=(11/8)*q1+g+2,
    q3(g)=(11/8)*q2(g)+g+2,           |Q_j|<q_j(g).

They retain native signed source adversity. In particular q1 uses
|p+6*t0|<=125/16 and the incoming first glass plate bound 35/32. From
(3)-(5), a positive affine upper envelope is

    F_sj/d < (125/42)*[1+(3-j)g/d+(13/16)q_j(g)/d]
                                 +(61/48)*4(3-j)/d.    (6)

All coefficients of g and the constant numerator are nonnegative, so the
native maximum occurs at g=15,d=50. Exact arithmetic gives respectively

    5801749/1075200 <11/2,
    46320871/8601600 <11/2,
    5269415/917504 <6.                                 (7)

Together with the v15 lower floor on every safe stage, these prove (1).
The rounded closed gain intervals are conservative. They bound staircase
responses; (7) is not asserted for general unflattened three-prism paths.

## 4. One common baseline and mixed-sign row constraints

At the all-flat endpoint every air direction equals the original incoming
a0, every transfer M equals one, and t0=a0/sqrt(1-a0^2). Starting from
P0=p+6*t0, the exact three-plate recurrence gives

    B0 = p+(6+2g+d)*t0+3a0*sum_(j=1)^3 1/sqrt(n_j^2-a0^2). (8)

This is constant across time for a fixed system/axis. The two axes have
their respective incoming beam and source coordinates. The baseline is
affine in the same unknown Z=(d,g,p_x,p_y); its remaining coefficients
depend on unknown glass and beam. It is not an observed or calibrated
offset. Terminal-only F0 and all-flat B0 are distinct reference functions.

For x_j=A_j u_j, put x_j^+=max(x_j,0), x_j^-=min(x_j,0),
l=1/3125 and U=(11/2,11/2,6). Then

    L(x)=sum_j [l*x_j^+ +U_j*x_j^-],
    U(x)=sum_j [U_j*x_j^+ +l*x_j^-],
    d*L(x) <= F-B0 <= d*U(x).                          (9)

This handles mixed signs, exact rotor zeros, collisions and zero wedges.
It is an outer relaxation: independent choices of gains inside these
intervals are not claimed physically realizable. The original rotor
recurrence, shared amplitudes and native priors remain imposed separately.

For componentwise error bands |F_k-y_k|<=e_k, all qualifying rows of the
same axis necessarily admit the SAME baseline in the intersection

    max_k [y_k-e_k-d*U(x_k)]
       <= B0 <= min_k [y_k+e_k-d*L(x_k)].                (10)

The baseline's actual physical expression (8) may further restrict this
intersection. This is not an independent error-box interpretation of an
RMS budget: a per-axis N-sample RMS allowance eta supplies e_k=sqrt(N)*eta,
or one may retain the joint norm support directly. Qualification and error
bounds must concern the same data-compatible candidate subset and original
coordinates. No observations are instantiated here.

The v11 generic direct-column cone machinery can compute supports for (9).
The new physical premise is the qualified fifteen-degree staircase and its
common reference, not a new generic support algorithm. In particular (10)
does not compare arbitrary candidate endpoints along an unjustified path.

## 5. Sharper terminal-flat band on original small-output rows

Assume the original row satisfies the v16 gate

    |F|<=d/14-17501/25984.

Let F0 flatten only prism 3. The first staircase stage is safe and
|F|/d<1/14. Reusing the exact v17 inverse-transfer and tangent identities,
but now with Delta<1, gives

    |1/M-1|<26/109,  1/M<135/109,
    |t_out-t_in|<65/84,
    |F0|/d<135/(14*109)+65/84+26/109
               =10079/9156<9/8.                        (11)

The exact gap to 9/8 is 443/18312. Positivity of the full terminal
response on this safe interval bounds every intervening output by its
endpoints. Substitution into the v16 fifteen-degree band therefore gives

    F_s3 >= [(3057-1791*9/8)/11000]*d
               =(8337/88000)*d,
    F_s3<6*d.                                          (12)

The upper bound is the third case of (7). Thus the exact terminal-flat
gain has the closed bounds in (12). It improves the v17 lower gain by the
factor 2779/391 without modifying that frozen proof.

Because gamma_3 in the all-flat telescope is this same first step, directly
v16-qualified rows can also use lower vector
(1/3125,1/3125,8337/88000) in (9). Rows admitted only by half-margin or
order-hull inheritance use the uniform lower vector unless a separate
terminal-band premise is proved. The common baseline remains (8), not F0.

The finite terminal harmonic argument from v17 can replace its gains by
8337/88000 and 6 under these same data hypotheses, while retaining original
N, both axis RMS budgets, closed amplitude sectors and zero amplitudes.
An actual source wrapper must verify those bindings. This note supplies
the theorem and free algebra controls only; it certifies no numerical
optical cell, physical reconstruction or global computation cost.
