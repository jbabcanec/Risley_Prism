> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROW_COUPLING_V20_2026_09_27.md)

# Coupling original rows near a qualified fifteen-degree state

This v20 result preserves all native glass, geometry, beam, source and rotor
unknowns, signed and zero wedges, collisions, and the original physical prism
order. Frozen v1-v19 files are unchanged. Controls use free symbols, exact
scalar envelopes and unrelated generic functions. Actual-source compilation
is symbolic; all numerical optical, rotor and observation paths are forbidden.

The new physical statement is a **local mixed-row bound through fifteen
degrees**, with an explicit path test. It is not a claim that two arbitrary
half-margin endpoints have an admissible connecting segment. Its constants
are conservative; no useful optical-cell contraction has been executed.

## 1. Existing results and exact row equality

The v12 rotor/hardware transport applies throughout the seven-degree box.
MONOTONE_SAMPLE_TRANSPORT_V16 already proves same-location equality and the
shared-RMS flow dual for a generic slope relaxation. SUPPORT_FLOW_SOURCE_V16
binds seven-degree mixed-pair costs to the original source. V17 establishes
fifteen-degree ordered rectangles and data-qualified order hulls. Those
methods, including the earlier T5 ordering work, are credited here.

For one axis, write the original output as F(s;H), where
s_j=A_j*u_j, A_j=sin(ax_j), and H denotes the same fixed but unknown hardware,
beam and source. The canonical recurrence has no other sample dependence.
Consequently identical effective triples give identical output whenever both
original endpoints are admitted on the same canonical branch. Complete rotor
state equality is sufficient, but unnecessary when a wedge is zero. This
identity needs no fifteen-degree or output-margin assumption and no division
by A_j. It is an equality of original outputs, not merely clipped extensions.
Opposite axes are different scalar functions and are never equated this way.

The v19 independent-row-gain cone loses that equality. If every rotor is
stationary, the exact same-axis output is constant. For a fixed effective
state its relaxed rows may nevertheless vary independently throughout

    B0 + sum_j [min(L_j*r_j*v_j,U_j*r_j*v_j),
                max(L_j*r_j*v_j,U_j*r_j*v_j)],

where r_j=d*|A_j| and v_j is the signed rotor component. The interval width
is sum_j (U_j-L_j)*r_j*|v_j|. If it is positive, any nonconstant sequence
inside this interval satisfies the row cone. Even exact optimization of every
support functional cannot exclude it. Stronger lower gains shrink this
relaxation but do not restore the missing equality. This is a symbolic
limitation of the relaxation, not an instantiated optical record or a claim
of ambiguity in the original stationary model.

## 2. An explicit connecting tube

Use the original per-prism scalars

    B=sqrt(n^2-a^2), c=sqrt(1-s^2), q=a*c+B*s, T=B*c-a*s,
    R=sqrt(1-q^2), b=q*c-R*s, v=q*s+R*c,
    M=B*R/(v*T), f_a=1/M, f_s=v*(T-R)/(c*R).

Throughout native fifteen-degree faces, |s|<13/50 and c>24/25.
Incoming |a|<1 gives B>4/5 and, before transmission is assumed,
T>(4/5)(24/25)-13/50=127/250. Thus q_a=T/B>0 and q_s=T/c>0.

On the auxiliary quarter-margin region R>=1/2, energy gives
T^2=R^2+n^2-1>=47/50>(24/25)^2. Also |q|<=sqrt(3)/2<7/8,
and

    v=R*c+q*s >12/25-91/400=101/400>1/4.

Reciprocity retains its correlated factors:

    1/M=(c-a*s/B)*(c+q*s/R)
        <(53/40)*(291/200)=15423/8000<2.

Both factors are positive. The first equals T/B and is also <4/3;
the second equals v/R. Since n<29/16, Delta=T-R<21/16. Therefore

    q_a<4/3, q_s<2, f_a<2, 0<f_s<175/64<3.          (1)

Let s and t lie in the native fifteen-degree effective-sine cube, and suppose
the original row at s has all three half-margins R_i^2>=1/2. Put
delta_j=|t_j-s_j|. If

    8*delta_1+4*delta_2+2*delta_3 <=3/20,              (2)

the whole straight segment s+z(t-s), 0<=z<=1, has R_i^2>1/4 and positive
forward verticals. To prove this without circular reasoning, continue from
the half-margin anchor until a first quarter-margin boundary. While inside,
(1) bounds changes of outgoing a_1,a_2 by
3*delta_1 and 6*delta_1+3*delta_2. Hence changes of q_1,q_2,q_3 are bounded by

    2*delta_1,
    4*delta_1+2*delta_2,
    8*delta_1+4*delta_2+2*delta_3.

Each is at most3/20. At the anchor |q_i|<=sqrt(1/2)<71/100, so the alleged
first boundary still has |q_i|<43/50 and q_i^2<3/4, a contradiction.
The already established vertical, B and T bounds preclude an earlier
singularity. The same fixed unknown hardware/source is retained along this
analytic comparison path; intermediate independent faces need not correspond
to physical simultaneous rotor times.

## 3. Original unflattened output bounds on that tube

This section bounds absolute derivatives of the **unflattened three-prism
output**. It does not reuse the v19 staircase lower gains as original
derivative bounds. The global transfer theorem gives 0<M<11/8 on every
transmitted forward branch. Define Q_i=P_(i-1)+3*a_(i-1)/B_i and
P_i=M_i*Q_i+ell_i*b_i/v_i, ell=(gap,gap,d).

The exact contact and adjoint identities from the frozen response notes are

    C=(B/T)*(s+q*R*v/T),
    D=s*{c*[1-n^2*(R/T)^3]+s*(n^2-1)*(q/T)^3},
    Z_i=product_(r>i) M_r, J_i=3*n_i^2/B_i^3,
    Eactual_(i-1)=Z_i*M_i*J_i
        +Z_i*(ell_i-Q_i*D_i)/(M_i*v_i^3)+Eactual_i/M_i,
    F_s_i=f_s_i*[Z_i*(ell_i-Q_i*C_i)/v_i^3+Eactual_i],
    Eactual_3=0.                                         (3)

No sign of either contact position or angular adjoint is assumed. On this
quarter tube, B/T=c+q*s/T<5/4, |q|*R<=1/2 and T>24/25 give
|C|<(5/4)*(13/50+25/48)<1. Since T^2>=n^2*R^2,
0<1-n^2*(R/T)^3<1, and (n^2-1)/T^3<=1/sqrt(n^2-1)<5/4,
the second contact identity gives |D|<689/2000<7/20.
Moreover J<20, f_s<175/64 and f_s/v^3<175/4.

Normalize positions and adjoints by the same unknown d>=50. Full native
|p|<=5, |tan beam|<15/32 and P0=p+6*tan beam imply |P0|/d<=5/32.
The bounds |b/v|<4 and gap/d<=3/10 give

    qbar=(37/160,2039/1280,7097/2048),  |Q_i|/d<qbar_i.

Put U=11/8, e_3=0, ellbar=(3/10,3/10,1), and recursively

    e_(i-1)=U^(3-i)*[11/20+128*(ellbar_i+(7/20)*qbar_i)]+2*e_i.

Taking absolute values in (3) proves |Eactual_i|/d<e_i. The resulting bounds

    |F_s_i|/d < (175/4)*U^(3-i)*(ellbar_i+qbar_i)+(175/64)*e_i
               = (16471777,7289905,1600375)_i/8192
               < (2011,890,196)_i                         (4)

hold throughout the tube, for every retained native hardware/source choice.
Thus (2) proves the finite-row estimate

    |F(t)-F(s)| <= d*(2011*delta_1+890*delta_2+196*delta_3). (5)

These large constants are not offered as practical inverse condition numbers.
Their useful distinction from the independent-gain cone is that the bound
tends to zero at identical states. For example, if all native speeds approach
zero while phases, wedges and hardware remain unknown, the qualified local
cost tends to zero; the independent-gain interval width need not.

For ordered half-margin endpoints the stronger directional v17 constraint
also remains available: if t>=s, then F(t)-F(s)>=d*sum(t_j-s_j)/3125.
The implementation combines applicable directional bounds. It never extends
the seven-degree mixed-pair constants or assumes half-margin convexity.

## 4. Stable source differences and proof interface

The source compiler authenticates the actual reduced graph through the frozen
v19 source, retaining all eighteen inputs, narrowed candidate bounds, native
binary64 glass endpoints, original output indices/clock/order and the entire
operation-domain prefix. Selected differences depend only on the nine wedge,
speed and phase coordinates; the remaining hardware is covered by the theorem
and remains an original candidate obligation.

To retain cancellation near stationary motion, set z=co+i*si, where
co=1-2*h^2/(1+h^2), si=2*h/(1+h^2), h=tan(pi*dt*N). Starting e_0=0, the
exact recurrence e_(l+1)=(z-1)+z*e_l gives e_l=z^l-1. Then

    rotor_i-rotor_j = orientation*rotor_min(i,j)*e_|i-j|.

The compiler multiplies this by the same signed A. The displayed co-1 and si
have explicit h factors; no cancellation of independently boxed phases is
needed. It neither tests nor numerically evaluates a rotor value in controls.
Zero speed, zero amplitude and collisions require no division or omitted
branch. Both base rotor components may be auxiliary source outputs without
requiring observations on the unselected axis.

The future numerical wrapper would freshly replay source, pairs, target row
mapping, full contained input box and original per-axis RMS allowances, then
enclose the differences. Exact zero differences authorize equality directly.
For a nonzero near pair it requires at least one direct v16 output qualification
and exact native15 membership. For the v17 order bound it requires both.
Missing paths, failed margins, missing directions or resource exhaustion remain
unresolved. All source numerical APIs are implemented but unexecuted.

Generic coupling costs accept explicit premise flags and mark their provenance
unproved. A nonnegative same-axis directed flow forms lambda by divergence and
aggregates all edge costs before applying exactly one noise charge per axis:

    lambda*y - sum_e alpha_e*C_e
        > sqrt(N)*eta_x*||lambda_x|| + sqrt(N)*eta_y*||lambda_y||.

Only this strict gap excludes the generic relaxation. Original N survives
subsampling; equality survives; no independently selected error is assigned
to each edge. A generic certificate is not an optical exclusion until its
source and every positively used cost premise have been freshly established.
The complete lower/upper pair costs can also be used as the v20 profile's
shared row constraints. No optical usefulness or global inverse is asserted.
