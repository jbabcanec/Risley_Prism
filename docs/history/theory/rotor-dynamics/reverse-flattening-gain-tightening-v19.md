> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md)

# Stronger physical gains for the reverse-flattening reference cone

September 27, 2026. New v19 work; frozen v1-v18 files are unchanged. No
optical state, rotor, observation, expression, derivative box, contractor
or forward/inverse map is numerically evaluated. The controls use free
symbolic identities and exact whole-domain scalar envelopes only, plus
explicitly unrelated generic gain-support arithmetic.

On every qualified fifteen-degree half-margin axis/time row, the v18 exact
common-baseline representation now has the stronger uniform gain windows

    F-B0=sum_j gamma_j*A_j*u_j,
    gamma_j/d in [59/200,11/2], [6/25,11/2], [21/1000,6]. (1)

All native glass, signed source, beam, gap and distance ranges are retained,
as are arbitrary speeds, phases, collisions and zero wedges. None is
calibrated. Qualification means the original three normalized exit-root
squares at this axis/time row are at least1/2, for example by the v16 output
gate or a complete v17 order-hull proof. No all-torus margin is assumed.

Rows directly qualified by the v16 output gate retain the stronger terminal
lower bound8337/88000 from v18; their lower vector is therefore
(59/200,6/25,8337/88000). That terminal result is prior work, not a new v19
output band. The new result is the much stronger uniform lower bounds
available from the exact *later-flat* physical formula.

These early-prism bounds apply on the reverse-flattening staircase. They
are not asserted for derivatives with all later wedges unflattened and do
not replace the v15 general conditional inverse modulus. This note proves
no arbitrary mixed-sign comparison path, joint uniqueness, optical
reconstruction or full18 recovery.

## 1. Frozen physical identity and retained hardware

Use the v15/v18 one-axis notation

    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, v=q*s+R*c, Delta=T-R,
    B=sqrt(n^2-a^2), c=sqrt(1-s^2),
    f_s=b_s=v*Delta/(c*R), C=-M_s*v^3/f_s.

On the half-margin class, q^2<=1/2, v^2>1/2, c>24/25,
|s|<13/50, |C|<13/16 and |q|/R<=1. The native stored-binary index
interval is contained in the outward rational interval
13/10<=n<1801/1000<29/16. No binary endpoint is tightened to a decimal one.

The v18 proof establishes that flattening prisms3, then2, then1 preserves
the half-margin at each qualified row. During stage j, all earlier prisms
stay fixed and all later faces are flat. Their air direction is b and their
transfer gain is one. The exact full response during that stage is

    F_sj = K_j*(D_j-Q_j*C_j)+f_sj*sum_(r>j) J_r,
    K_j=f_sj/v_j^3=Delta_j/(c_j*R_j*v_j^2),
    D_j=d+(3-j)g,
    J_r=3*n_r^2/(n_r^2-b^2)^(3/2).                     (2)

The earlier signed-source position estimates remain

    |Q1|<q1=285/32,
    |Q2|<q2(g)=(11/8)*q1+g+2,
    |Q3|<q3(g)=(11/8)*q2(g)+g+2.                       (3)

Every source and beam contribution is already present in (3). The same
unknown gap occurs in both free-space legs, and the native geometry remains
d in[50,200], g in[2,15]. We retain this dependence until minimization.

## 2. Lower factors and a sign-safe contact estimate

Since T^2-R^2=n^2-1, T<=n and R<=1,

    Delta=(n^2-1)/(T+R)>=n-1>=3/10.

All factors c,R,v are positive and at most one. Consequently

    K=Delta/(c*R*v^2)>=3/10.                            (4)

For the separate plate term, the exact outgoing vertical identity gives

    f_s=Delta*(1+q*s/(c*R))
         >(3/10)*(1-13/48)=7/32,                       (5)

because |q|/R<=1 and |s|/c<13/48. Each later flat plate satisfies

    J_r=3n_r^2/B_r^3 >=3/n_r >48/29,                   (6)

using B_r<=n_r and the outward upper bound n_r<29/16. No index is fixed.

One cannot multiply a lower factor by an uncontrolled negative bracket.
First prove, throughout the full native geometry rectangle,

    D_j-Q_j*C_j > P_j(d,g)=d+(3-j)g-(13/16)q_j(g)>0.     (7)

These are affine functions of the common d,g. Their exact minima are

    P1_min=23943/512       at d=50,g=2,
    P2_min=158925/4096     at d=50,g=2,
    P3_min=115151/32768    at d=50,g=15.

All are strictly positive. Only after (7) may we combine (2),(4)--(6):

    F_sj/d > L_j(d,g)
       =[(3/10)P_j(d,g)+(7/32)(3-j)(48/29)]/d.          (8)

This avoids the general backward source-gain loss that produced the old
d/3125 floor. The favorable downstream flat-plate derivatives are retained,
while the complete possible signed contact adversity remains charged.

## 3. Exact minimization, including the distance sign

Write L_j(d,g)=3/10+r_j(g)/d. At each fixed d>0, L1 and L2 increase with
g, and L3 decreases with g. Their gap minima therefore occur at2,2,15,
respectively. At those minimizing gaps each r_j is strictly negative, so
the remaining distance minimum is d=50. This order matters: r1 becomes
positive for some larger gaps, and an assertion that d=50 minimizes at
every gap would be false.

The resulting exact uniform lower bounds, before convenient rounding, are

    L1_min=2190561/7424000 >59/200,
    L2_min=2851311/11878400 >6/25,
    L3_min=345453/16384000 >21/1000.                    (9)

The positive gaps in (9) are481/7424000,99/2375680 and1389/16384000.
The rounded lower bounds improve on1/3125 by factors7375/8,750 and525/8.
These are mathematical envelope improvements, not measured recovery rates
or a claim of similar improvement in global computation cost.

The exact staircase integral defining gamma_j in v18 averages (8) with the
same fixed d,g, glasses and source. Thus (9) transfers directly to (1),
including negative or zero s_j; its definition requires no division by a
wedge or rotor factor. The v18 upper bounds11/2,11/2,6 are unchanged.

## 4. Optional correlation with unknown glass and geometry

Before replacing indices by native constants, the same argument retains

    K_j>=n_j-1,
    f_sj>(35/48)(n_j-1),
    J_r>=3/n_r.

It therefore gives the candidate-dependent lower bound

    gamma_j/d >= (n_j-1)*{1+[(3-j)g-(13/16)q_j(g)
                                   +(35/16)sum_(r>j)1/n_r]/d}. (10)

The contact bracket is positive by (7), so substituting index endpoints in
(10) is sign-safe. Replacing n_j-1 by3/10 and every reciprocal downstream
index by16/29 recovers (8). Equation(10) retains correlations between gain,
glass and geometry as unknown variables; it does not supply their true
values or assert that endpoint extremes are physically attained together.
Use (1) when an implementation requires fixed certified gain constants.

## 5. Consequence and implementation boundary

Replacing the v18 lower gain vector by (1) nests each independent gain box
inside its old version. Hence the common-baseline lower row support can
only increase and its upper support can only decrease. For any fixed signed
dual, its maximum support over the smaller gain box cannot increase. This
is a monotone strengthening of that necessary relaxation, not proof that a
particular optical cell will be excluded.

The same exact common baseline B0, original source/row association, fifteen-
degree membership, row qualification and original-axis RMS budgets remain
required. If the third lower8337/88000 is used, the direct output-band proof
must also be retained; half-margin alone only authorizes21/1000 here.
The source-specific affine support reduction from v18 applies immediately
to the fixed constants in (1). No new engine, actual optical enclosure,
observation, inverse run or driver claim is introduced by this author note.
